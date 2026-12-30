"""Tests for MADIS integrated profiler winds."""

from datetime import datetime, timezone
import gzip
from pathlib import Path
import tempfile
import unittest

import numpy as np
import xarray as xr

from observations.config import AssimilationWindowConfig, ObservationSourceConfig
from observations.channels import pressure_channel
from observations.grids import rotate_earth_winds_to_hrrr_grid
from observations.schema import ObservationKind
from observations.sources.madis_profiler import (
    MadisProfilerAsset,
    download_madis_profiler,
    prepare_madis_profiler_observations,
)

UTC = timezone.utc
ANALYSIS = datetime(2024, 5, 6, 23, 30, tzinfo=UTC)
LEVELS = [900, 1000]
HEIGHTS = [1000, 100]


def config() -> ObservationSourceConfig:
    return ObservationSourceConfig(
        source_id="madis_profiler", source_type="madis_profiler",
        representation=ObservationKind.POINT,
        variance_scale=0.2,
        assimilation_window=AssimilationWindowConfig(60, 0),
        options={
            "dataset_path": "LDAD/profiler/netCDF", "variables": ["UGRD", "VGRD"],
            "model_level_heights_msl_m": dict(zip(LEVELS, HEIGHTS)),
            "native_altitude_reference": "agl_plus_station_elevation_to_msl",
            "maximum_height_difference_m": 150,
            "download_attempts": 1, "download_retry_seconds": 0, "grid_id": "hrrr-conus",
        },
    )


def write_raw(path: Path) -> None:
    dataset = xr.Dataset({
        "observationTime": (("recNum",), [ANALYSIS.timestamp() - 300]),
        "providerId": (("recNum",), np.asarray([b"TEST"])),
        "stationType": (("recNum",), [2]),
        "latitude": (("recNum",), [39.5]), "longitude": (("recNum",), [-100.5]),
        "elevation": (("recNum",), [100.0]),
        "levels": (("recNum", "level"), [[0.0, 900.0, 1100.0]]),
        "uComponent": (("recNum", "level"), [[10.0, 20.0, 80.0]]),
        "vComponent": (("recNum", "level"), [[0.0, -10.0, 80.0]]),
        "uComponentDD": (("recNum", "level"), np.asarray([[b"G", b"G", b"B"]])),
        "vComponentDD": (("recNum", "level"), np.asarray([[b"G", b"G", b"B"]])),
    })
    dataset.to_netcdf(path)


class MadisProfilerTest(unittest.TestCase):
    def test_download_uses_verified_archive_path_and_decompresses(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            source = Path(name) / "source.nc"; write_raw(source)
            requested: list[str] = []
            def get(url, timeout, user_agent, username, password):
                requested.append(url)
                return gzip.compress(source.read_bytes())
            asset = download_madis_profiler(ANALYSIS, name, config(), http_get=get)
            self.assertTrue(asset.path.is_file())
            self.assertEqual(len(asset.paths), 2)
            self.assertTrue(all("LDAD/profiler/netCDF" in url for url in requested))
            self.assertFalse(any(Path(name).glob("*.part")))

    def test_prepare_maps_agl_plus_elevation_and_rejects_bad_qc(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name); raw = directory / "profiler.nc"; write_raw(raw)
            grid = directory / "grid.npz"
            np.savez(grid, lats=np.asarray([[39, 39], [40, 40]], dtype="f4"), lons=np.asarray([[-101, -100], [-101, -100]], dtype="f4"))
            normalization = directory / "normalization.nc"
            stats = np.asarray(
                [np.zeros(20), np.full(20, 2), np.full(20, -100), np.full(20, 100)],
                dtype="f4",
            )
            xr.Dataset({"UGRD": (("stat", "level"), stats), "VGRD": (("stat", "level"), stats)}).to_netcdf(normalization)
            asset = MadisProfilerAsset((raw,), ("test",), ANALYSIS)
            output = directory / "obs.npz"
            observations = prepare_madis_profiler_observations(asset, ANALYSIS, grid, normalization, output, config())
            expected_u, expected_v = rotate_earth_winds_to_hrrr_grid(
                [20 * 0.5144444444444445, 10 * 0.5144444444444445],
                [-10 * 0.5144444444444445, 0.0],
                [-100.5, -100.5],
                grid,
            )
            np.testing.assert_allclose(observations.values[pressure_channel("UGRD", 900)], [[expected_u[0] / 2]])
            np.testing.assert_allclose(observations.values[pressure_channel("VGRD", 900)], [[expected_v[0] / 2]])
            np.testing.assert_allclose(observations.values[pressure_channel("UGRD", 1000)], [[expected_u[1] / 2]])
            self.assertEqual(observations.metadata.attributes["rass_temperature_policy"], "not_assimilated_requires_virtual_temperature_operator")
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
