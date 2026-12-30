"""Tests for PO.DAAC ASCAT surface-wind ingestion."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import warnings

import numpy as np
import xarray as xr

from observations.config import AssimilationWindowConfig, ObservationSourceConfig
from observations.grids import rotate_earth_winds_to_hrrr_grid
from observations.schema import ObservationKind
from observations.sources.ascat import (
    AscatAsset,
    AscatAuthenticationError,
    AscatAvailabilityError,
    download_ascat_observations,
    prepare_ascat_observations,
)

UTC = timezone.utc
ANALYSIS = datetime(2024, 5, 7, 2, tzinfo=UTC)
URL = "https://archive.podaac.earthdata.nasa.gov/podaac-ops-cumulus-protected/ASCATB-L2-25km/sample.nc"


def config(
    token_file: str = "~/earthdata_token.txt",
) -> ObservationSourceConfig:
    return ObservationSourceConfig(
        source_id="ascat", source_type="ascat", representation=ObservationKind.POINT,
        variance_scale=0.2,
        assimilation_window=AssimilationWindowConfig(180, 0),
        options={
            "short_names": ["ASCATB-L2-25km", "ASCATC-L2-25km"],
            "bounding_box": [-130, 20, -60, 55],
            "token_file": token_file,
            "variables": ["UGRD10M", "VGRD10M"],
            "direction_convention": "oceanographic_to_degrees_true",
            "quality_reject_mask": 7856832, "quality_required": True,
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
    dataset["lat"].attrs["missing_value"] = np.float32(1.0e30)
    dataset["lat"].encoding["_FillValue"] = np.float32(9.96921e36)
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
        with tempfile.TemporaryDirectory() as name:
            token_path = Path(name) / "earthdata_token.txt"
            token_path.write_text("token\n", encoding="utf-8")
            asset = download_ascat_observations(
                ANALYSIS, name, config(str(token_path)),
                json_get=lookup, downloader=transfer,
            )
            self.assertEqual(len(calls), 2)
            self.assertIn("short_name=ASCATB-L2-25km", calls[0])
            self.assertEqual(len(asset.paths), 1)
            self.assertTrue(asset.manifest_path and asset.manifest_path.is_file())
            manifest = json.loads(asset.manifest_path.read_text())
            self.assertEqual(manifest["schema"], "hrrrcast-ascat-cmr-cache-v1")

    def test_download_requires_earthdata_token(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            lookup = Mock(return_value=cmr_payload())
            with self.assertRaisesRegex(
                AscatAuthenticationError,
                "Earthdata token file does not exist",
            ):
                download_ascat_observations(
                    ANALYSIS,
                    name,
                    config(str(Path(name) / "earthdata_token.txt")),
                    json_get=lookup,
                )
            lookup.assert_not_called()

    def test_download_reads_configured_earthdata_token_file(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            token_path = Path(name) / "earthdata_token.txt"
            token_path.write_text("private-token\n", encoding="utf-8")
            token_path.chmod(0o644)
            received_tokens: list[str] = []

            def transfer(url, path, token, timeout, user_agent):
                received_tokens.append(token)
                raw_dataset().to_netcdf(path)

            download_ascat_observations(
                ANALYSIS,
                Path(name) / "output",
                config(str(token_path)),
                json_get=lambda *_: cmr_payload(),
                downloader=transfer,
            )

            self.assertEqual(received_tokens, ["private-token"])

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
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                observations = prepare_ascat_observations(
                    asset, ANALYSIS, grid, normalization, output, config()
                )
            self.assertFalse(
                any(
                    isinstance(item.message, xr.SerializationWarning)
                    for item in caught
                )
            )
            expected_u, expected_v = rotate_earth_winds_to_hrrr_grid(
                [-10.0, 0.0], [0.0, 8.0], [-100.5, -100.5], grid
            )
            np.testing.assert_allclose(observations.values[124], [expected_u / 2.0], atol=1e-6)
            np.testing.assert_allclose(observations.values[125], [expected_v / 2.0], atol=1e-6)
            self.assertIsNone(observations.variances)
            self.assertTrue(output.is_file())

    def test_prepare_reports_no_vectors_in_domain_as_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name); raw = directory / "sample.nc"; raw_dataset().to_netcdf(raw)
            asset = AscatAsset((raw,), (URL,), ("sample",), (ANALYSIS,), (ANALYSIS,), ANALYSIS)
            with (
                patch(
                    "observations.sources.ascat.load_hrrr_grid",
                    return_value=(np.zeros((2, 2)), np.zeros((2, 2))),
                ),
                patch(
                    "observations.sources.ascat.lat_lon_to_hrrr_fractional_coordinates",
                    return_value=(np.zeros((2, 2)), np.asarray([False, False])),
                ),
            ):
                with self.assertRaisesRegex(
                    AscatAvailabilityError,
                    "No ASCAT vectors are inside the HRRR domain",
                ):
                    prepare_ascat_observations(
                        asset, ANALYSIS, "grid.npz", "normalization.nc",
                        directory / "obs.npz", config(),
                    )


if __name__ == "__main__":
    unittest.main()
