"""Tests for PO.DAAC ASCAT surface-wind ingestion."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr

from observations.config import AssimilationWindowConfig, ObservationSourceConfig
from observations.schema import ObservationKind
from observations.sources.ascat import (
    AscatAsset,
    AscatAuthenticationError,
    download_ascat_observations,
    prepare_ascat_observations,
)

UTC = timezone.utc
ANALYSIS = datetime(2024, 5, 7, 2, tzinfo=UTC)
URL = "https://archive.podaac.earthdata.nasa.gov/podaac-ops-cumulus-protected/ASCATB-L2-25km/sample.nc"


def config() -> ObservationSourceConfig:
    return ObservationSourceConfig(
        source_id="ascat", source_type="ascat", representation=ObservationKind.POINT,
        assimilation_window=AssimilationWindowConfig(180, 0),
        options={
            "short_names": ["ASCATB-L2-25km", "ASCATC-L2-25km"],
            "bounding_box": [-130, 20, -60, 55], "token_env": "EARTHDATA_TOKEN",
            "variables": ["UGRD10M", "VGRD10M"],
            "channel_indices": {"UGRD10M": 124, "VGRD10M": 125},
            "direction_convention": "oceanographic_to_degrees_true",
            "quality_reject_mask": 7856832, "quality_required": True,
            "error_stddevs": {"UGRD10M": 2.5, "VGRD10M": 2.5},
            "surface_level": 20, "download_attempts": 1, "download_retry_seconds": 0,
        },
    )


def raw_dataset() -> xr.Dataset:
    seconds = (ANALYSIS - datetime(1970, 1, 1, tzinfo=UTC)).total_seconds()
    dataset = xr.Dataset({
        "lat": (("row", "cell"), [[39.5, 39.5, 39.5]]),
        "lon": (("row", "cell"), [[-100.5, -100.5, -100.5]]),
        "time": (("row",), [seconds - 600]),
        "wind_speed": (("row", "cell"), [[10.0, 20.0, 8.0]]),
        "wind_dir": (("row", "cell"), [[270.0, 180.0, 0.0]]),
        "wvc_quality_flag": (("row", "cell"), np.asarray([[0, 512, 0]], dtype=np.int32)),
    })
    dataset["time"].attrs["units"] = "seconds since 1970-01-01 00:00:00"
    return dataset


def cmr_payload() -> dict:
    return {"feed": {"entry": [{
        "title": "sample", "time_start": "2024-05-07T01:00:00Z", "time_end": "2024-05-07T02:30:00Z",
        "updated": "2024-05-07T03:00:00Z", "links": [{"href": URL}],
    }]}}


class AscatTest(unittest.TestCase):
    def test_download_queries_each_collection_and_writes_manifest(self) -> None:
        calls: list[str] = []
        def lookup(url, timeout, user_agent):
            calls.append(url)
            return cmr_payload()
        def transfer(url, path, token, timeout, user_agent):
            raw_dataset().to_netcdf(path)
        with tempfile.TemporaryDirectory() as name, patch.dict("os.environ", {"EARTHDATA_TOKEN": "token"}):
            asset = download_ascat_observations(ANALYSIS, name, config(), json_get=lookup, downloader=transfer)
            self.assertEqual(len(calls), 2)
            self.assertIn("short_name=ASCATB-L2-25km", calls[0])
            self.assertEqual(len(asset.paths), 1)
            self.assertTrue(asset.manifest_path and asset.manifest_path.is_file())
            manifest = json.loads(asset.manifest_path.read_text())
            self.assertEqual(manifest["schema"], "hrrrcast-ascat-cmr-cache-v1")

    def test_download_requires_earthdata_token(self) -> None:
        with tempfile.TemporaryDirectory() as name, patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(AscatAuthenticationError):
                download_ascat_observations(ANALYSIS, name, config(), json_get=lambda *args: cmr_payload())

    def test_prepare_filters_quality_and_converts_direction(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name); raw = directory / "sample.nc"; raw_dataset().to_netcdf(raw)
            grid = directory / "grid.npz"
            np.savez(grid, lats=np.asarray([[39, 39], [40, 40]], dtype="f4"), lons=np.asarray([[-101, -100], [-101, -100]], dtype="f4"))
            normalization = directory / "normalization.nc"
            stats = np.asarray([0, 2, -100, 100], dtype="f4")
            xr.Dataset({"UGRD10M": (("stat",), stats), "VGRD10M": (("stat",), stats)}).to_netcdf(normalization)
            asset = AscatAsset((raw,), (URL,), ("sample",), (ANALYSIS,), (ANALYSIS,), ANALYSIS)
            output = directory / "obs.npz"
            observations = prepare_ascat_observations(asset, ANALYSIS, grid, normalization, output, config())
            np.testing.assert_allclose(observations.values[124], [[-5.0, 0.0]], atol=1e-6)
            np.testing.assert_allclose(observations.values[125], [[0.0, 4.0]], atol=1e-6)
            np.testing.assert_allclose(observations.variances[124], [[1.5625, 1.5625]])
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
