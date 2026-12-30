"""Tests for GOES-R ABI Derived Motion Winds observations."""

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
import xarray as xr

from observations import AssimilationWindowConfig, ObservationKind, ObservationSourceConfig
from observations.grids import rotate_earth_winds_to_hrrr_grid
from observations.sources import (
    GoesWindsAsset,
    band_from_path,
    download_goes_winds,
    find_nearest_wind_files,
    prepare_goes_winds_observations,
)


LEVELS = [
    200, 300, 350, 400, 450, 500, 550, 600, 650, 700,
    750, 800, 825, 850, 875, 900, 925, 950, 975, 1000,
]
NAME_C02 = (
    "OR_ABI-L2-DMWF-M6C02_G16_"
    "s20241272300205_e20241272309513_c20241272321137.nc"
)
NAME_C14 = (
    "OR_ABI-L2-DMWF-M6C14_G16_"
    "s20241272300205_e20241272309513_c20241272321137.nc"
)


class FakeStore:
    def __init__(self, objects, publications=None):
        self.objects = dict(objects)
        self.publications = dict(publications or {})

    def ls(self, prefix):
        return [key for key in self.objects if key.startswith(prefix)]

    def open(self, path, mode):
        return BytesIO(self.objects[path])

    def info(self, path):
        info = {"size": len(self.objects[path])}
        if path in self.publications:
            info["LastModified"] = self.publications[path]
        return info


def config(*, bands=(2, 14), before=90):
    return ObservationSourceConfig(
        source_id="goes_winds",
        source_type="goes_winds",
        representation=ObservationKind.POINT,
        enabled=False,
        required=False,
        variance_scale=0.2,
        assimilation_window=AssimilationWindowConfig(before, 0),
        options={
            "product": "ABI-L2-DMWF",
            "sector": "east",
            "satellite": 16,
            "bands": list(bands),
            "variables": ["UGRD", "VGRD"],
            "maximum_pressure_difference_hpa": 35,
            "download_attempts": 1,
            "download_retry_seconds": 0,
            "grid_id": "hrrr-conus",
        },
    )


class GoesWindsTest(unittest.TestCase):
    def test_band_from_path(self):
        self.assertEqual(band_from_path(NAME_C02), 2)
        self.assertEqual(band_from_path(NAME_C14), 14)

    def test_find_nearest_requires_complete_scan(self):
        prefix = "noaa-goes16/ABI-L2-DMWF/2024/127/23/"
        store = FakeStore({prefix + NAME_C02: b"2", prefix + NAME_C14: b"14"})
        keys, scan_time = find_nearest_wind_files(
            store,
            datetime(2024, 5, 6, 23, 10),
            product="ABI-L2-DMWF",
            satellite=16,
            bands=(2, 14),
            before_minutes=90,
            after_minutes=0,
        )
        self.assertEqual(tuple(Path(key).name for key in keys), (NAME_C02, NAME_C14))
        self.assertEqual(scan_time, datetime(2024, 5, 6, 23, 0, 20))

    def test_find_nearest_rejects_scan_published_after_cutoff(self):
        prefix = "noaa-goes16/ABI-L2-DMWF/2024/127/23/"
        later_c02 = NAME_C02.replace("s20241272300205", "s20241272310205")
        later_c14 = NAME_C14.replace("s20241272300205", "s20241272310205")
        keys = [
            prefix + NAME_C02,
            prefix + NAME_C14,
            prefix + later_c02,
            prefix + later_c14,
        ]
        publications = {
            keys[0]: datetime(2024, 5, 6, 23, 5),
            keys[1]: datetime(2024, 5, 6, 23, 5),
            keys[2]: datetime(2024, 5, 6, 23, 45),
            keys[3]: datetime(2024, 5, 6, 23, 45),
        }
        store = FakeStore({key: b"data" for key in keys}, publications)
        selected, scan_time = find_nearest_wind_files(
            store,
            datetime(2024, 5, 6, 23, 10),
            product="ABI-L2-DMWF",
            satellite=16,
            bands=(2, 14),
            before_minutes=60,
            after_minutes=30,
            publication_cutoff=datetime(2024, 5, 6, 23, 40),
            require_publication_time=True,
        )
        self.assertEqual(tuple(Path(key).name for key in selected), (NAME_C02, NAME_C14))
        self.assertEqual(scan_time, datetime(2024, 5, 6, 23, 0, 20))

    def test_download_writes_each_band_atomically(self):
        prefix = "noaa-goes16/ABI-L2-DMWF/2024/127/23/"
        store = FakeStore({prefix + NAME_C02: b"two", prefix + NAME_C14: b"fourteen"})
        with tempfile.TemporaryDirectory() as directory:
            asset = download_goes_winds(
                datetime(2024, 5, 6, 23, 10, tzinfo=timezone.utc),
                directory,
                config(),
                store,
            )
            self.assertEqual([path.read_bytes() for path in asset.paths], [b"two", b"fourteen"])
            self.assertFalse(any(Path(directory).glob("*.part")))

    def test_prepare_filters_dqf_and_maps_pressure_channels(self):
        analysis = datetime(2024, 5, 6, 23, 10, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            raw_path = directory / NAME_C02
            seconds = (analysis - datetime(2000, 1, 1, 12, tzinfo=timezone.utc)).total_seconds()
            dataset = xr.Dataset(
                {
                    "lat": (("nMeasures",), np.asarray([39.5, 39.5, 39.5])),
                    "lon": (("nMeasures",), np.asarray([-100.5, -100.5, -100.5])),
                    "time": (("nMeasures",), np.asarray([seconds, seconds, seconds])),
                    "pressure": (("nMeasures",), np.asarray([900.0, 900.0, 740.0], dtype=np.float32)),
                    "wind_speed": (("nMeasures",), np.asarray([10.0, 20.0, 8.0], dtype=np.float32)),
                    "wind_direction": (("nMeasures",), np.asarray([270.0, 180.0, 0.0], dtype=np.float32)),
                    "DQF": (("nMeasures",), np.asarray([0, 1, 0], dtype=np.int8)),
                }
            )
            dataset["time"].attrs["units"] = "seconds since 2000-01-01 12:00:00"
            dataset.to_netcdf(raw_path)

            grid_path = directory / "grid.npz"
            lats = np.asarray([[39.0, 39.0], [40.0, 40.0]], dtype=np.float32)
            lons = np.asarray([[-101.0, -100.0], [-101.0, -100.0]], dtype=np.float32)
            np.savez(grid_path, lats=lats, lons=lons)

            normalization_path = directory / "normalization.nc"
            stats = np.vstack(
                [np.zeros(20), np.full(20, 2.0), np.full(20, -100.0), np.full(20, 100.0)]
            ).astype(np.float32)
            xr.Dataset(
                {
                    "UGRD": (("stat", "level"), stats),
                    "VGRD": (("stat", "level"), stats),
                }
            ).to_netcdf(normalization_path)
            output_path = directory / "goes_winds_obs.npz"
            asset = GoesWindsAsset(
                (raw_path,), ("noaa-goes16/" + NAME_C02,),
                datetime(2024, 5, 6, 23, 0, 20), 16,
            )

            observations = prepare_goes_winds_observations(
                asset, analysis, grid_path, normalization_path, output_path, config(bands=(2,))
            )

            level_900 = LEVELS.index(900)
            level_750 = LEVELS.index(750)
            u900 = level_900
            v900 = 20 + level_900
            v750 = 20 + level_750
            expected_u, expected_v = rotate_earth_winds_to_hrrr_grid(
                [10.0, 0.0], [0.0, -8.0], [-100.5, -100.5], grid_path
            )
            np.testing.assert_allclose(observations.values[u900], [[expected_u[0] / 2.0]], atol=1e-6)
            np.testing.assert_allclose(observations.values[v900], [[expected_v[0] / 2.0]], atol=1e-6)
            np.testing.assert_allclose(observations.values[v750], [[expected_v[1] / 2.0]], atol=1e-6)
            self.assertIsNone(observations.variances)
            self.assertTrue(output_path.is_file())
            self.assertEqual(observations.metadata.attributes["quality_policy"], "DQF equals zero")


if __name__ == "__main__":
    unittest.main()
