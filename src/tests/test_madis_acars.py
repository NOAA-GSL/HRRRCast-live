"""Focused tests for archived MADIS ACARS aircraft observation ingestion."""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
import warnings

import numpy as np
import xarray as xr

from observations.config import AssimilationWindowConfig, ObservationSourceConfig
from observations.schema import ObservationKind, PointObservationSet
from observations.sources.madis_acars import (
    MadisAcarsAsset,
    MadisAcarsAvailabilityError,
    download_madis_acars,
    find_local_madis_acars,
    prepare_madis_acars_observations,
    _pressure_from_pressure_altitude_meters,
    _specific_humidity,
)


UTC = timezone.utc
ANALYSIS_TIME = datetime(2024, 5, 6, 23, 30, tzinfo=UTC)
MODEL_PRESSURE_LEVELS = [
    200,
    300,
    350,
    400,
    450,
    500,
    550,
    600,
    650,
    700,
    750,
    800,
    825,
    850,
    875,
    900,
    925,
    950,
    975,
    1000,
]


def _config(**option_updates: object) -> ObservationSourceConfig:
    options: dict[str, object] = {
        "variables": ["UGRD", "VGRD", "TMP", "SPFH"],
        "maximum_log_pressure_distance": 0.01,
        "maximum_pressure_difference_hpa": 5.0,
        "error_stddevs": {
            "UGRD": 3.0,
            "VGRD": 3.0,
            "TMP": 1.0,
            "SPFH": 0.001,
        },
        "require_received_time": True,
        "download_attempts": 2,
        "download_retry_seconds": 0.0,
        "request_timeout_seconds": 5.0,
    }
    options.update(option_updates)
    return ObservationSourceConfig(
        source_id="madis_acars",
        source_type="madis_acars",
        representation=ObservationKind.POINT,
        assimilation_window=AssimilationWindowConfig(40, 20),
        options=options,
    )


def _epoch(minute: int) -> float:
    return datetime(2024, 5, 6, 23, minute, tzinfo=UTC).timestamp()


def _write_acars(path: Path, *, missing_time_received: bool = False) -> None:
    # rec0 is fully valid and should map near 900 hPa.
    # rec1 is after the causal received-time cutoff and must be excluded.
    # rec2 fails DD QC descriptors and must be excluded.
    # rec3 is valid but too far from any configured level under strict tolerance.
    received_times = np.asarray(
        [
            _epoch(45),
            datetime(2024, 5, 6, 23, 55, tzinfo=UTC).timestamp(),
            _epoch(31),
            _epoch(26),
        ],
        np.float64,
    )
    dataset = xr.Dataset(
        {
            "latitude": ("recNum", np.asarray([35.0, 35.2, 35.5, 36.0], np.float32)),
            "longitude": ("recNum", np.asarray([-97.0, -97.2, -97.5, -98.0], np.float32)),
            "altitude": ("recNum", np.asarray([1000.0, 1000.0, 1100.0, 6000.0], np.float32)),
            "timeObs": ("recNum", np.asarray([_epoch(40), _epoch(35), _epoch(30), _epoch(25)], np.float64)),
            "timeReceived": (
                "recNum",
                np.full(4, np.nan, dtype=np.float64)
                if missing_time_received
                else received_times,
            ),
            "fileTimeFSL": ("recNum", received_times),
            "temperature": ("recNum", np.asarray([290.0, 291.0, 289.0, 280.0], np.float32)),
            "dewpoint": ("recNum", np.asarray([280.0, 281.0, 279.0, 265.0], np.float32)),
            "windDir": ("recNum", np.asarray([270.0, 180.0, 90.0, 45.0], np.float32)),
            "windSpeed": ("recNum", np.asarray([10.0, 12.0, 8.0, 30.0], np.float32)),
            "altitudeDD": ("recNum", np.asarray([b"V", b"V", b"V", b"V"], dtype="S1")),
            "temperatureDD": ("recNum", np.asarray([b"V", b"V", b"X", b"V"], dtype="S1")),
            "dewpointDD": ("recNum", np.asarray([b"V", b"V", b"B", b"V"], dtype="S1")),
            "windDirDD": ("recNum", np.asarray([b"V", b"V", b"Q", b"V"], dtype="S1")),
            "windSpeedDD": ("recNum", np.asarray([b"V", b"V", b"V", b"V"], dtype="S1")),
            "tailNumber": ("recNum", np.asarray([b"T1", b"T2", b"T3", b"T4"], dtype="S2")),
            "flight": ("recNum", np.asarray([b"F1", b"F2", b"F3", b"F4"], dtype="S2")),
            "vertAccel": ("recNum", np.asarray([1.0, 2.0, 3.0, 4.0], np.float32)),
        }
    )
    dataset["vertAccel"].attrs["missing_value"] = np.float32(0.0)
    dataset["vertAccel"].encoding["_FillValue"] = np.float32(99999.0)
    dataset.to_netcdf(path, engine="scipy")


def _write_normalization(path: Path) -> None:
    level_count = len(MODEL_PRESSURE_LEVELS)
    xr.Dataset(
        {
            "TMP": (("stat", "level"), np.vstack([np.full(level_count, 280.0), np.full(level_count, 5.0)]).astype(np.float32)),
            "UGRD": (("stat", "level"), np.vstack([np.zeros(level_count), np.full(level_count, 2.0)]).astype(np.float32)),
            "VGRD": (("stat", "level"), np.vstack([np.zeros(level_count), np.full(level_count, 2.0)]).astype(np.float32)),
            "SPFH": (("stat", "level"), np.vstack([np.full(level_count, 0.0069), np.full(level_count, 0.001)]).astype(np.float32)),
        }
    ).to_netcdf(path, engine="scipy")


class MadisAcarsTest(unittest.TestCase):
    def test_download_uses_public_hourly_path_retries_and_atomic_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            source = directory / "source.nc"
            _write_acars(source)
            payload = gzip.compress(source.read_bytes())
            calls: list[str] = []
            first_acars_request = True

            def get(
                url: str,
                timeout: float,
                user_agent: str,
                username: str | None,
                password: str | None,
            ) -> bytes:
                nonlocal first_acars_request
                calls.append(url)
                self.assertEqual(timeout, 5.0)
                self.assertIn("MADIS", user_agent)
                self.assertIsNone(username)
                self.assertIsNone(password)
                if first_acars_request:
                    first_acars_request = False
                    raise URLError("transient")
                return payload

            config = _config()
            asset = download_madis_acars(
                ANALYSIS_TIME,
                directory / "cache",
                config,
                http_get=get,
                now=lambda: datetime(2024, 5, 7, tzinfo=UTC),
            )
            self.assertEqual(len(asset.paths), 2)
            self.assertTrue(all(path.read_bytes().startswith(b"CDF") for path in asset.paths))
            self.assertTrue(all("/point/acars/netcdf/" in url for url in calls))
            self.assertFalse(any((directory / "cache").glob("*.part")))

            cached = download_madis_acars(
                ANALYSIS_TIME,
                directory / "cache",
                config,
                http_get=lambda *_: self.fail("cache should avoid HTTP"),
            )
            self.assertEqual(cached.paths, asset.paths)
            discovered = find_local_madis_acars(directory / "cache", ANALYSIS_TIME, config)
            self.assertEqual(discovered.paths, asset.paths)

    def test_download_falls_back_to_rolling_realtime_tree_after_archive_404(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            source = directory / "source.nc"
            _write_acars(source)
            payload = gzip.compress(source.read_bytes())
            calls: list[str] = []

            def get(url: str, *_: object) -> bytes:
                calls.append(url)
                if "/data/archive/" in url:
                    raise HTTPError(url, 404, "Not Found", None, None)
                return payload

            config = _config(
                realtime_root="/madisPublic1/data",
                download_attempts=1,
            )
            cache = directory / "cache"
            asset = download_madis_acars(
                ANALYSIS_TIME,
                cache,
                config,
                http_get=get,
            )

            self.assertEqual(len(calls), 2 * len(asset.paths))
            self.assertTrue(all("/data/archive/" in url for url in calls[::2]))
            self.assertTrue(
                all(
                    "/madisPublic1/data/point/acars/netcdf/" in url
                    for url in asset.request_urls
                )
            )
            self.assertTrue(all("/data/archive/" not in url for url in asset.request_urls))

            discovered = find_local_madis_acars(cache, ANALYSIS_TIME, config)
            self.assertEqual(discovered.request_urls, asset.request_urls)

    def test_prepare_applies_causality_qc_level_mapping_and_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            raw_path = directory / "acars.nc"
            normalization_path = directory / "normalization.nc"
            output_path = directory / "prepared.npz"
            _write_acars(raw_path, missing_time_received=True)
            _write_normalization(normalization_path)
            asset = MadisAcarsAsset(
                (raw_path,),
                ("https://example.test/20240506_2300.gz",),
                datetime(2024, 5, 7, tzinfo=UTC),
            )

            def fake_project(latitudes, longitudes, *_):
                size = len(latitudes)
                return (
                    np.column_stack((np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64) + 10.0)),
                    np.ones(size, dtype=bool),
                )

            with (
                patch(
                    "observations.sources.madis_acars.load_hrrr_grid",
                    return_value=(np.zeros((2, 2)), np.zeros((2, 2))),
                ),
                patch(
                    "observations.sources.madis_acars.lat_lon_to_hrrr_fractional_coordinates",
                    side_effect=fake_project,
                ),
            ):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = prepare_madis_acars_observations(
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
            level_index_900 = MODEL_PRESSURE_LEVELS.index(900)
            channels = (
                level_index_900,
                20 + level_index_900,
                60 + level_index_900,
                100 + level_index_900,
            )
            self.assertEqual(result.channels, channels)
            self.assertEqual(restored.channels, channels)

            np.testing.assert_allclose(result.values[60 + level_index_900], [[2.0]], atol=1e-6)
            np.testing.assert_allclose(result.values[level_index_900], [[5.0]], atol=1e-6)
            np.testing.assert_allclose(result.values[20 + level_index_900], [[0.0]], atol=1e-5)

            pressure_hpa = _pressure_from_pressure_altitude_meters(1000.0) * 0.01
            q = _specific_humidity(280.0, pressure_hpa)
            np.testing.assert_allclose(
                result.values[100 + level_index_900],
                [[(q - 0.0069) / 0.001]],
                atol=1e-4,
            )

            np.testing.assert_allclose(result.variances[60 + level_index_900], [[0.04]])
            np.testing.assert_allclose(result.variances[level_index_900], [[2.25]])
            np.testing.assert_allclose(result.variances[20 + level_index_900], [[2.25]])
            np.testing.assert_allclose(result.variances[100 + level_index_900], [[1.0]], atol=1e-6)
            np.testing.assert_allclose(result.locations[level_index_900], [[0.0, 10.0, float(level_index_900)]])

            self.assertNotIn("tailNumber", result.metadata.attributes)
            self.assertNotIn("flight", result.metadata.attributes)
            self.assertEqual(
                result.metadata.attributes["received_time_selection"],
                "timeReceived_fallback_to_fileTimeFSL",
            )

    def test_pressure_altitude_conversion_matches_standard_atmosphere_reference_points(self) -> None:
        self.assertAlmostEqual(_pressure_from_pressure_altitude_meters(0.0), 101325.0, places=1)
        self.assertAlmostEqual(_pressure_from_pressure_altitude_meters(11000.0), 22632.1, places=0)

    def test_prepare_reports_normal_unavailability_when_no_reports_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            raw_path = directory / "acars.nc"
            normalization_path = directory / "normalization.nc"
            _write_acars(raw_path)
            _write_normalization(normalization_path)
            asset = MadisAcarsAsset(
                (raw_path,),
                (raw_path.as_uri(),),
                datetime(2024, 5, 7, tzinfo=UTC),
            )

            with self.assertRaisesRegex(
                MadisAcarsAvailabilityError, "No causally available"
            ):
                prepare_madis_acars_observations(
                    asset,
                    datetime(2024, 5, 8, tzinfo=UTC),
                    directory / "grid.npz",
                    normalization_path,
                    directory / "prepared.npz",
                    _config(),
                )


if __name__ == "__main__":
    unittest.main()