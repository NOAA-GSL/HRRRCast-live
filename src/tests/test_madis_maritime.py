"""Tests for MADIS maritime ship and buoy observations."""

from datetime import datetime, timezone
import gzip
from pathlib import Path
import tempfile
import unittest

import numpy as np
import xarray as xr

from observations.config import AssimilationWindowConfig, ObservationSourceConfig
from observations.schema import ObservationKind
from observations.sources.madis_maritime import MadisMaritimeAsset, download_madis_maritime, prepare_madis_maritime_observations

UTC = timezone.utc
ANALYSIS = datetime(2024, 5, 6, 23, 30, tzinfo=UTC)


def config() -> ObservationSourceConfig:
    return ObservationSourceConfig(
        source_id="madis_maritime", source_type="madis_maritime", representation=ObservationKind.POINT,
        assimilation_window=AssimilationWindowConfig(75, 0),
        options={"dataset_path": "point/maritime/netcdf", "variables": ["T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA"],
                 "channel_indices": {"MSLMA": 121, "T2M": 123, "UGRD10M": 124, "VGRD10M": 125, "D2M": 128},
                 "error_stddevs": {"MSLMA": 150, "T2M": 1.2, "D2M": 1.8, "UGRD10M": 2.5, "VGRD10M": 2.5},
                 "surface_level": 20, "download_attempts": 1, "download_retry_seconds": 0},
    )


def write_raw(path: Path) -> None:
    dataset = xr.Dataset({
        "stationName": (("recNum",), np.asarray([b"SHIP1", b"LATE"])),
        "latitude": (("recNum",), [39.5, 39.5]), "longitude": (("recNum",), [-100.5, -100.5]),
        "timeObs": (("recNum",), [ANALYSIS.timestamp() - 600, ANALYSIS.timestamp() - 600]),
        "timeReceived": (("recNum",), [ANALYSIS.timestamp() - 60, ANALYSIS.timestamp() + 60]),
        "dataPlatformType": (("recNum",), [1, 1]),
        "windSpeed": (("recNum",), [10.0, 20.0]), "windDir": (("recNum",), [270.0, 180.0]),
        "windSpeedDD": (("recNum",), np.asarray([b"G", b"G"])), "windDirDD": (("recNum",), np.asarray([b"G", b"G"])),
        "temperature": (("recNum",), [290.0, 300.0]), "temperatureDD": (("recNum",), np.asarray([b"G", b"G"])),
        "dewpoint": (("recNum",), [285.0, 295.0]), "dewpointDD": (("recNum",), np.asarray([b"G", b"G"])),
        "seaLevelPress": (("recNum",), [101000.0, 102000.0]), "seaLevelPressDD": (("recNum",), np.asarray([b"G", b"G"])),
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
            xr.Dataset({value: (("stat",), stats) for value in ["T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA"]}).to_netcdf(normalization)
            output = directory / "obs.npz"
            observations = prepare_madis_maritime_observations(MadisMaritimeAsset((raw,), ("test",), ANALYSIS), ANALYSIS, grid, normalization, output, config())
            np.testing.assert_allclose(observations.values[124], [[5.0]], atol=1e-6)
            np.testing.assert_allclose(observations.values[125], [[0.0]], atol=1e-6)
            np.testing.assert_allclose(observations.values[123], [[145.0]])
            self.assertEqual(observations.metadata.attributes["platform_types"], [1])
            self.assertTrue(output.is_file())


if __name__ == "__main__": unittest.main()
