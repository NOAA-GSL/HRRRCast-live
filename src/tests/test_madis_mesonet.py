"""Focused tests for public MADIS integrated mesonet ingestion."""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import xarray as xr

from observations.config import AssimilationWindowConfig, ObservationSourceConfig
from observations.grids import rotate_earth_winds_to_hrrr_grid
from observations.schema import ObservationKind, PointObservationSet
from observations.sources.madis_mesonet import (
    MadisMesonetAsset,
    download_madis_mesonet,
    find_local_madis_mesonet,
    prepare_madis_mesonet_observations,
)
from observations.sources._surface_pressure import (
    adjust_station_pressure_to_model_surface,
)


UTC = timezone.utc
ANALYSIS_TIME = datetime(2024, 5, 6, 23, 30, tzinfo=UTC)


def _config(**option_updates: object) -> ObservationSourceConfig:
    options: dict[str, object] = {
        "variables": ["T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA", "VIS"],
        "surface_level": 20.0,
        "visibility_censored_values_meters": [2000.0],
        "visibility_censored_value_tolerance_meters": 10.0,
        "download_attempts": 1,
        "download_retry_seconds": 0.0,
        "request_timeout_seconds": 5.0,
    }
    options.update(option_updates)
    return ObservationSourceConfig(
        source_id="madis_mesonet",
        source_type="madis_mesonet",
        representation=ObservationKind.POINT,
        variance_scale=0.2,
        assimilation_window=AssimilationWindowConfig(40, 20),
        options=options,
    )


def _epoch(minute: int) -> float:
    return datetime(2024, 5, 6, 23, minute, tzinfo=UTC).timestamp()


def _write_mesonet(path: Path) -> None:
    # A has two reports equally distant from analysis; the earlier one must
    # win. B is restricted, C fails
    # temperature QC, and D was received after the causal window end.
    dataset = xr.Dataset(
        {
            "latitude": ("recNum", np.asarray([35.0, 35.0, 36.0, 37.0, 38.0], np.float32)),
            "longitude": ("recNum", np.asarray([-97.0, -97.0, -98.0, -99.0, -100.0], np.float32)),
            "elevation": ("recNum", np.asarray([300.0, 300.0, 200.0, 100.0, 250.0], np.float32)),
            "observationTime": ("recNum", np.asarray([_epoch(20), _epoch(40), _epoch(35), _epoch(30), _epoch(25)])),
            "reportTime": ("recNum", np.asarray([_epoch(21), _epoch(41), _epoch(36), _epoch(31), _epoch(26)])),
            "receivedTime": ("recNum", np.asarray([_epoch(21), _epoch(42), _epoch(36), _epoch(31), datetime(2024, 5, 7, 0, 1, tzinfo=UTC).timestamp()])),
            "providerId": ("recNum", np.asarray([b"A1", b"A1", b"B1", b"C1", b"D1"], dtype="S2")),
            "stationId": ("recNum", np.asarray([b"STA", b"STA", b"STB", b"STC", b"STD"], dtype="S3")),
            "dataProvider": ("recNum", np.asarray([b"GPSMET", b"GPSMET", b"PRIVATE", b"STATE", b"STATE"], dtype="S7")),
            "stationType": ("recNum", np.asarray([b"GPSMET", b"GPSMET", b"MESO", b"MESO", b"MESO"], dtype="S6")),
            "restrictedDataLevel": ("recNum", np.asarray([0, 0, 2, 0, 0], np.int16)),
            "temperature": ("recNum", np.asarray([289.0, 290.0, 300.0, 295.0, 294.0], np.float32)),
            "temperatureDD": ("recNum", np.asarray([b"V", b"V", b"V", b"X", b"V"], dtype="S1")),
            "dewpoint": ("recNum", np.asarray([279.0, 280.0, 285.0, np.nan, 282.0], np.float32)),
            "dewpointDD": ("recNum", np.asarray([b"V", b"V", b"V", b"Z", b"V"], dtype="S1")),
            "windSpeed": ("recNum", np.asarray([8.0, 10.0, 4.0, np.nan, 3.0], np.float32)),
            "windSpeedDD": ("recNum", np.asarray([b"V", b"V", b"V", b"Z", b"V"], dtype="S1")),
            "windDir": ("recNum", np.asarray([270.0, 270.0, 180.0, np.nan, 90.0], np.float32)),
            "windDirDD": ("recNum", np.asarray([b"V", b"V", b"V", b"Z", b"V"], dtype="S1")),
            "seaLevelPressure": ("recNum", np.asarray([99900.0, 100000.0, 100100.0, np.nan, 100200.0], np.float32)),
            "seaLevelPressureDD": ("recNum", np.asarray([b"V", b"V", b"V", b"Z", b"V"], dtype="S1")),
            "stationPressure": ("recNum", np.asarray([95000.0, 95100.0, 96000.0, 97000.0, 98000.0], np.float32)),
            "stationPressureDD": ("recNum", np.asarray([b"V", b"V", b"V", b"X", b"V"], dtype="S1")),
            "visibility": ("recNum", np.asarray([1500.0, 1600.0, 1000.0, 2009.0, 100.0], np.float32)),
            "visibilityDD": ("recNum", np.asarray([b"C", b"C", b"C", b"C", b"X"], dtype="S1")),
            "totalColumnPWV": ("recNum", np.asarray([2.1, 2.3, 3.0, np.nan, 1.8], np.float32)),
            "numSkyCoverObs": ("recNum", np.asarray([2, 1, 1, 1, 1], np.int32)),
            "skyCvr": (
                ("recNum", "maxSkyCover"),
                np.asarray(
                    [
                        [b"BKN", b"FEW"],
                        [b"OVC", b""],
                        [b"OVC", b""],
                        [b"FEW", b""],
                        [b"BKN", b""],
                    ],
                    dtype="S3",
                ),
            ),
            "skyCovLayerBase": (
                ("recNum", "maxSkyCover"),
                np.asarray(
                    [
                        [1000.0, 500.0],
                        [900.0, np.nan],
                        [500.0, np.nan],
                        [700.0, np.nan],
                        [600.0, np.nan],
                    ],
                    np.float32,
                ),
            ),
        },
        attrs={"license": "MADIS test restriction notice"},
    )
    dataset["totalColumnPWV"].attrs.update(
        long_name="Total column precipitable water vapor",
        units="centimeters",
        standard_name="atmosphere_water_vapor_content",
    )
    dataset["latitude"].attrs["missing_value"] = np.float32(-9999.0)
    dataset["latitude"].encoding["_FillValue"] = np.float32(3.4028235e38)
    dataset.to_netcdf(path, engine="scipy")


def _write_normalization(path: Path) -> None:
    xr.Dataset(
        {
            "T2M": ("stat", np.asarray([280.0, 5.0], np.float32)),
            "D2M": ("stat", np.asarray([275.0, 5.0], np.float32)),
            "UGRD10M": ("stat", np.asarray([0.0, 2.0], np.float32)),
            "VGRD10M": ("stat", np.asarray([0.0, 2.0], np.float32)),
            "MSLMA": ("stat", np.asarray([100000.0, 1000.0], np.float32)),
            "VIS": ("stat", np.asarray([9.0, 1.0], np.float32)),
            "PRES": ("stat", np.asarray([100000.0, 1000.0], np.float32)),
            "HGTCC": ("stat", np.asarray([7.0, 2.0], np.float32)),
        }
    ).to_netcdf(path, engine="scipy")


class MadisMesonetTest(unittest.TestCase):
    def test_download_uses_public_hourly_path_and_reuses_atomic_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            source = directory / "source.nc"
            _write_mesonet(source)
            payload = gzip.compress(source.read_bytes())
            calls: list[str] = []

            def get(
                url: str,
                timeout: float,
                user_agent: str,
                username: str | None,
                password: str | None,
            ) -> bytes:
                calls.append(url)
                self.assertEqual(timeout, 5.0)
                self.assertIn("MADIS", user_agent)
                self.assertIsNone(username)
                self.assertIsNone(password)
                return payload

            config = _config()
            asset = download_madis_mesonet(
                ANALYSIS_TIME,
                directory / "cache",
                config,
                http_get=get,
                now=lambda: datetime(2024, 5, 7, tzinfo=UTC),
            )
            self.assertEqual(len(asset.paths), 2)
            self.assertTrue(all(path.read_bytes().startswith(b"CDF") for path in asset.paths))
            self.assertTrue(all("/LDAD/mesonet/netCDF/" in url for url in calls))
            self.assertFalse(any((directory / "cache").glob("*.part")))

            cached = download_madis_mesonet(
                ANALYSIS_TIME,
                directory / "cache",
                config,
                http_get=lambda *_: self.fail("cache should avoid HTTP"),
            )
            self.assertEqual(cached.paths, asset.paths)
            discovered = find_local_madis_mesonet(
                directory / "cache", ANALYSIS_TIME, config
            )
            self.assertEqual(discovered.paths, asset.paths)

    def test_prepare_maps_surface_fields_and_preserves_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            raw_path = directory / "mesonet.nc"
            normalization_path = directory / "normalization.nc"
            output_path = directory / "prepared.npz"
            _write_mesonet(raw_path)
            _write_normalization(normalization_path)
            asset = MadisMesonetAsset(
                (raw_path,),
                ("https://example.test/20240506_2300.gz",),
                datetime(2024, 5, 7, tzinfo=UTC),
            )
            coordinates = np.asarray(
                [[10.0, 20.0], [11.0, 21.0], [12.0, 22.0]], dtype=np.float64
            )
            with (
                patch(
                    "observations.sources.madis_mesonet.load_hrrr_grid",
                    return_value=(np.zeros((2, 2)), np.zeros((2, 2))),
                ),
                patch(
                    "observations.sources.madis_mesonet.lat_lon_to_hrrr_fractional_coordinates",
                    return_value=(coordinates, np.ones(3, dtype=bool)),
                ),
            ):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = prepare_madis_mesonet_observations(
                        asset,
                        ANALYSIS_TIME,
                        directory / "grid.npz",
                        normalization_path,
                        output_path,
                        _config(),
                    )

            self.assertFalse(
                any(isinstance(item.message, xr.SerializationWarning) for item in caught)
            )

            self.assertTrue(output_path.is_file())
            restored = PointObservationSet.load_npz(output_path)
            self.assertEqual(result.channels, (121, 123, 124, 125, 128, 133))
            self.assertEqual(restored.channels, result.channels)
            # Earlier equidistant GPSMET/A1 report wins; restricted B and late D are excluded.
            np.testing.assert_allclose(result.values[123], [[1.8]])
            np.testing.assert_allclose(result.values[128], [[0.8]])
            expected_u, expected_v = rotate_earth_winds_to_hrrr_grid(
                [8.0], [0.0], [-97.0], directory / "grid.npz"
            )
            np.testing.assert_allclose(result.values[124], [expected_u / 2.0], atol=1e-6)
            np.testing.assert_allclose(result.values[125], [expected_v / 2.0], atol=1e-6)
            np.testing.assert_allclose(result.values[121], [[-0.1]])
            np.testing.assert_allclose(
                result.values[133], [[np.log1p(1500.0) - 9.0]], atol=1e-6
            )
            np.testing.assert_allclose(result.locations[123], [[10.0, 20.0, 20.0]])
            np.testing.assert_allclose(result.locations[133], [[10.0, 20.0, 20.0]])

            attributes = result.metadata.attributes
            record = attributes["records_by_channel"]["123"][0]
            self.assertEqual(record["provider"], "GPSMET")
            self.assertEqual(record["provider_id"], "A1")
            self.assertEqual(record["restricted_data_level"], 0)
            self.assertIn("MADIS test restriction notice", attributes["licenses"])
            visibility_record = attributes["records_by_channel"]["133"][0]
            self.assertEqual(visibility_record["provider"], "GPSMET")
            self.assertEqual(attributes["transforms"], {"VIS": "log1p"})
            self.assertEqual(
                attributes["visibility_censored_values_meters"], [2000.0]
            )
            self.assertEqual(
                attributes["visibility_censored_value_tolerance_meters"], 10.0
            )
            gps_met = attributes["gps_met"]
            self.assertFalse(gps_met["mapped_to_model_channel"])
            self.assertIn("not pressure-level specific humidity", gps_met["mapping_note"])
            self.assertAlmostEqual(gps_met["records"][0]["total_column_pwv_cm"], 2.1, places=5)
            self.assertNotIn("SPFH", attributes["channel_indices"])

    def test_visibility_censoring_configuration_is_validated(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            raw_path = directory / "mesonet.nc"
            normalization_path = directory / "normalization.nc"
            _write_mesonet(raw_path)
            _write_normalization(normalization_path)
            asset = MadisMesonetAsset(
                (raw_path,),
                (raw_path.as_uri(),),
                datetime.now(UTC),
            )
            with self.assertRaisesRegex(ValueError, "tolerance.*non-negative"):
                prepare_madis_mesonet_observations(
                    asset,
                    ANALYSIS_TIME,
                    directory / "grid.npz",
                    normalization_path,
                    directory / "output.npz",
                    _config(visibility_censored_value_tolerance_meters=-1.0),
                )

    def test_prepare_adjusts_station_pressure_to_model_terrain(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            raw_path = directory / "mesonet.nc"
            normalization_path = directory / "normalization.nc"
            _write_mesonet(raw_path)
            _write_normalization(normalization_path)
            asset = MadisMesonetAsset(
                (raw_path,),
                (raw_path.as_uri(),),
                datetime.now(UTC),
            )
            coordinates = np.asarray(
                [[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]], dtype=np.float64
            )
            with (
                patch(
                    "observations.sources.madis_mesonet.load_hrrr_grid",
                    return_value=(np.zeros((2, 2)), np.zeros((2, 2))),
                ),
                patch(
                    "observations.sources.madis_mesonet.load_hrrr_orography",
                    return_value=np.full((2, 2), 100.0),
                ),
                patch(
                    "observations.sources.madis_mesonet.lat_lon_to_hrrr_fractional_coordinates",
                    return_value=(coordinates, np.ones(3, dtype=bool)),
                ),
            ):
                result = prepare_madis_mesonet_observations(
                    asset,
                    ANALYSIS_TIME,
                    directory / "grid.npz",
                    normalization_path,
                    directory / "prepared.npz",
                    _config(variables=["PRES"]),
                )

            expected = adjust_station_pressure_to_model_surface(
                95000.0, 300.0, 100.0, 289.0, 279.0
            )
            self.assertEqual(result.channels, (120,))
            np.testing.assert_allclose(
                result.values[120], [[(expected - 100000.0) / 1000.0]], rtol=1e-6
            )
            record = result.metadata.attributes["records_by_channel"]["120"][0]
            self.assertEqual(record["station_elevation_m"], 300.0)
            self.assertEqual(record["model_elevation_m"], 100.0)
            self.assertEqual(record["station_pressure_pa"], 95000.0)
            self.assertAlmostEqual(record["model_surface_pressure_pa"], expected)

    def test_prepare_derives_cloud_ceiling_height(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            raw_path = directory / "mesonet.nc"
            normalization_path = directory / "normalization.nc"
            _write_mesonet(raw_path)
            _write_normalization(normalization_path)
            asset = MadisMesonetAsset(
                (raw_path,),
                (raw_path.as_uri(),),
                datetime.now(UTC),
            )
            coordinates = np.asarray(
                [[10.0, 20.0], [11.0, 21.0], [12.0, 22.0]], dtype=np.float64
            )
            with (
                patch(
                    "observations.sources.madis_mesonet.load_hrrr_grid",
                    return_value=(np.zeros((2, 2)), np.zeros((2, 2))),
                ),
                patch(
                    "observations.sources.madis_mesonet.lat_lon_to_hrrr_fractional_coordinates",
                    return_value=(coordinates, np.ones(3, dtype=bool)),
                ),
            ):
                result = prepare_madis_mesonet_observations(
                    asset,
                    ANALYSIS_TIME,
                    directory / "grid.npz",
                    normalization_path,
                    directory / "prepared.npz",
                    _config(variables=["HGTCC"]),
                )

            geometric_height = 1300.0
            earth_radius = 6_356_766.0
            geopotential_height = (
                earth_radius * geometric_height / (earth_radius + geometric_height)
            )
            self.assertEqual(result.channels, (135,))
            np.testing.assert_allclose(
                result.values[135],
                [[(np.log1p(geopotential_height) - 7.0) / 2.0]],
                rtol=1e-6,
                atol=1e-7,
            )
            self.assertEqual(result.metadata.attributes["transforms"], {"HGTCC": "log1p"})
            processing = result.metadata.attributes["cloud_ceiling_processing"]
            self.assertEqual(processing["ceiling_cover_codes"], ["BKN", "OVC", "VV"])

    def test_column_pwv_cannot_be_configured_as_spfh(self) -> None:
        config = _config(
            variables=["SPFH"],
        )
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            raw_path = directory / "mesonet.nc"
            normalization_path = directory / "normalization.nc"
            _write_mesonet(raw_path)
            _write_normalization(normalization_path)
            asset = MadisMesonetAsset(
                (raw_path,),
                (raw_path.as_uri(),),
                datetime.now(UTC),
            )
            with self.assertRaisesRegex(ValueError, "column-integrated.*cannot be mapped to SPFH"):
                prepare_madis_mesonet_observations(
                    asset,
                    ANALYSIS_TIME,
                    directory / "grid.npz",
                    normalization_path,
                    directory / "output.npz",
                    config,
                )


if __name__ == "__main__":
    unittest.main()
