"""Tests for MADIS maritime ship and buoy observations."""

from dataclasses import replace
from datetime import datetime, timezone
import gzip
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError

import numpy as np
import xarray as xr

from observations.config import AssimilationWindowConfig, ObservationSourceConfig
from observations.grids import rotate_earth_winds_to_hrrr_grid
from observations.schema import ObservationKind
from observations.sources.madis_maritime import (
    MadisMaritimeAsset,
    MadisMaritimeRequestError,
    download_madis_maritime,
    prepare_madis_maritime_observations,
)
from observations.sources._normalization import surface_normalization_stats
from observations.sources._surface_pressure import adjust_station_pressure_to_model_surface
from transform import log_transform_array

UTC = timezone.utc
ANALYSIS = datetime(2024, 5, 6, 23, 30, tzinfo=UTC)


def config(after_minutes: int = 0) -> ObservationSourceConfig:
    return ObservationSourceConfig(
        source_id="madis_maritime", source_type="madis_maritime", representation=ObservationKind.POINT,
        variance_scale=0.2,
        assimilation_window=AssimilationWindowConfig(75, after_minutes),
        options={"dataset_path": "point/maritime/netcdf", "variables": ["T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA", "VIS"],
                 "surface_level": 20, "download_attempts": 1, "download_retry_seconds": 0},
    )


def write_raw(path: Path) -> None:
    dataset = xr.Dataset({
        "stationName": (("recNum",), np.asarray([b"SHIP1", b"LATE"])),
        "latitude": (("recNum",), [39.5, 39.5]), "longitude": (("recNum",), [-100.5, -100.5]),
        "elevation": (("recNum",), [0.0, 0.0]),
        "timeObs": (("recNum",), [ANALYSIS.timestamp() - 600, ANALYSIS.timestamp() - 600]),
        "timeReceived": (("recNum",), [ANALYSIS.timestamp() - 60, ANALYSIS.timestamp() + 60]),
        "dataPlatformType": (("recNum",), [1, 1]),
        "windSpeed": (("recNum",), [10.0, 20.0]), "windDir": (("recNum",), [270.0, 180.0]),
        "windSpeedDD": (("recNum",), np.asarray([b"G", b"G"])), "windDirDD": (("recNum",), np.asarray([b"G", b"G"])),
        "temperature": (("recNum",), [290.0, 300.0]), "temperatureDD": (("recNum",), np.asarray([b"G", b"G"])),
        "dewpoint": (("recNum",), [285.0, 295.0]), "dewpointDD": (("recNum",), np.asarray([b"G", b"G"])),
        "seaLevelPress": (("recNum",), [101000.0, 102000.0]), "seaLevelPressDD": (("recNum",), np.asarray([b"G", b"G"])),
        "stationPress": (("recNum",), [101000.0, 102000.0]), "stationPressDD": (("recNum",), np.asarray([b"G", b"G"])),
        "visibility": (("recNum",), [2400.0, 500.0]), "visibilityDD": (("recNum",), np.asarray([b"C", b"X"])),
        "totalCloudCover": (("recNum",), [7.5, 5.0]),
    })
    dataset.to_netcdf(path)


class MadisMaritimeTest(unittest.TestCase):
    def test_download_uses_public_maritime_path(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            source = Path(name) / "source.nc"; write_raw(source); urls: list[str] = []
            def get(url, *args): urls.append(url); return gzip.compress(source.read_bytes())
            asset = download_madis_maritime(ANALYSIS, name, config(), http_get=get)
            self.assertEqual(len(asset.paths), 2)
            self.assertTrue(all("point/maritime/netcdf" in url for url in urls))

    def test_prepare_enforces_receipt_causality_and_surface_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name); raw = directory / "raw.nc"; write_raw(raw)
            grid = directory / "grid.npz"; np.savez(grid, lats=np.asarray([[39, 39], [40, 40]], dtype="f4"), lons=np.asarray([[-101, -100], [-101, -100]], dtype="f4"))
            normalization = directory / "normalization.nc"; stats = np.asarray([0, 2, -1e9, 1e9], dtype="f4")
            xr.Dataset({value: (("stat",), stats) for value in ["T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA", "VIS"]}).to_netcdf(normalization)
            output = directory / "obs.npz"
            observations = prepare_madis_maritime_observations(MadisMaritimeAsset((raw,), ("test",), ANALYSIS), ANALYSIS, grid, normalization, output, config())
            expected_u, expected_v = rotate_earth_winds_to_hrrr_grid(
                [10.0], [0.0], [-100.5], grid
            )
            np.testing.assert_allclose(observations.values[124], [expected_u / 2.0], atol=1e-6)
            np.testing.assert_allclose(observations.values[125], [expected_v / 2.0], atol=1e-6)
            np.testing.assert_allclose(observations.values[123], [[145.0]])
            np.testing.assert_allclose(
                observations.values[133],
                [log_transform_array(np.asarray([2400.0], dtype=np.float32)) / 2.0],
            )
            self.assertEqual(observations.metadata.attributes["platform_types"], [1])
            self.assertEqual(observations.metadata.attributes["transforms"], {"VIS": "log1p"})
            self.assertTrue(output.is_file())

    def test_prepare_accepts_receipts_through_window_end(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            raw = directory / "raw.nc"
            write_raw(raw)
            grid = directory / "grid.npz"
            np.savez(
                grid,
                lats=np.asarray([[39, 39], [40, 40]], dtype="f4"),
                lons=np.asarray([[-101, -100], [-101, -100]], dtype="f4"),
            )
            normalization = directory / "normalization.nc"
            stats = np.asarray([0, 2, -1e9, 1e9], dtype="f4")
            xr.Dataset(
                {
                    value: (("stat",), stats)
                    for value in ["T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA", "VIS"]
                }
            ).to_netcdf(normalization)
            observations = prepare_madis_maritime_observations(
                MadisMaritimeAsset((raw,), ("test",), ANALYSIS),
                ANALYSIS,
                grid,
                normalization,
                directory / "obs.npz",
                config(after_minutes=30),
            )
            self.assertEqual(observations.values[123].shape, (1, 2))
            self.assertEqual(observations.values[133].shape, (1, 1))

    def test_prepare_adjusts_station_pressure_to_model_terrain(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            raw = directory / "raw.nc"
            write_raw(raw)
            grid = directory / "grid.npz"
            np.savez(
                grid,
                lats=np.asarray([[39, 39], [40, 40]], dtype="f4"),
                lons=np.asarray([[-101, -100], [-101, -100]], dtype="f4"),
                OROG_raw=np.full((2, 2), 100.0, dtype="f4"),
            )
            normalization = directory / "normalization.nc"
            xr.Dataset(
                {"PRES": (("stat",), np.asarray([100000.0, 1000.0], dtype="f4"))}
            ).to_netcdf(normalization)
            source_config = replace(
                config(),
                options={**config().options, "variables": ["PRES"]},
            )
            observations = prepare_madis_maritime_observations(
                MadisMaritimeAsset((raw,), ("test",), ANALYSIS),
                ANALYSIS,
                grid,
                normalization,
                directory / "obs.npz",
                source_config,
            )
            expected = adjust_station_pressure_to_model_surface(
                101000.0, 0.0, 100.0, 290.0, 285.0
            )
            self.assertEqual(observations.channels, (120,))
            np.testing.assert_allclose(
                observations.values[120],
                [[(expected - 100000.0) / 1000.0]],
                rtol=1e-6,
                atol=1e-5,
            )
            adjustment = observations.metadata.attributes["surface_pressure_adjustment"]
            self.assertEqual(adjustment["records"][0]["station_elevation_m"], 0.0)
            self.assertEqual(adjustment["records"][0]["model_elevation_m"], 100.0)
            self.assertAlmostEqual(
                adjustment["records"][0]["model_surface_pressure_pa"], expected
            )

    def test_prepare_converts_total_cloud_cover_to_percent(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            raw = directory / "raw.nc"
            write_raw(raw)
            grid = directory / "grid.npz"
            np.savez(
                grid,
                lats=np.asarray([[39, 39], [40, 40]], dtype="f4"),
                lons=np.asarray([[-101, -100], [-101, -100]], dtype="f4"),
            )
            normalization = directory / "normalization.nc"
            xr.Dataset(
                {"TCDC": (("stat",), np.asarray([50.0, 25.0], dtype="f4"))}
            ).to_netcdf(normalization)
            source_config = replace(
                config(),
                options={**config().options, "variables": ["TCDC"]},
            )
            observations = prepare_madis_maritime_observations(
                MadisMaritimeAsset((raw,), ("test",), ANALYSIS),
                ANALYSIS,
                grid,
                normalization,
                directory / "obs.npz",
                source_config,
            )
            self.assertEqual(observations.channels, (129,))
            np.testing.assert_allclose(observations.values[129], [[1.0]])
            processing = observations.metadata.attributes["cloud_cover_processing"]
            self.assertEqual(processing["conversion"], "multiply_by_10")
            self.assertEqual(processing["summary_qc"], "not_provided_by_MADIS_maritime")

    def test_permanent_http_error_is_not_retried(self) -> None:
        attempts = 0

        def get(url, *args):
            nonlocal attempts
            attempts += 1
            raise HTTPError(url, 403, "Forbidden", None, None)

        source_config = replace(
            config(),
            options={
                **config().options,
                "download_attempts": 3,
            },
        )
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaises(MadisMaritimeRequestError):
                download_madis_maritime(
                    ANALYSIS, name, source_config, http_get=get
                )
        self.assertEqual(attempts, 1)

    def test_surface_normalization_reduces_spatial_dimensions(self) -> None:
        statistics = xr.Dataset(
            {
                "T2M": (
                    ("stat", "y", "x"),
                    np.asarray(
                        [
                            [[2.0, 4.0], [6.0, 8.0]],
                            [[1.0, 3.0], [5.0, 7.0]],
                        ]
                    ),
                )
            }
        )
        self.assertEqual(
            surface_normalization_stats(statistics, "T2M"), (5.0, 4.0)
        )

if __name__ == "__main__": unittest.main()
