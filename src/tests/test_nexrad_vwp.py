"""Focused tests for public NOAA NEXRAD Level III VWP retrieval."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr

from observations.config import AssimilationWindowConfig, ObservationSourceConfig
from observations.channels import pressure_channel
from observations.grids import rotate_earth_winds_to_hrrr_grid
from observations.schema import ObservationKind
from observations.sources.nexrad_vwp import (
    NexradVwpAsset,
    NexradVwpAvailabilityError,
    NexradVwpDecodingError,
    NexradVwpLevel,
    _DecodedVwp,
    _create_anonymous_s3_filesystem,
    _parse_vad_table,
    _vad_radar_from_path,
    _vad_time_from_path,
    download_nexrad_vwp,
    find_local_vad,
    find_nearest_vwp,
    prepare_nexrad_vwp_observations,
    vad_asset_from_path,
)


UTC = timezone.utc
ANALYSIS_TIME = datetime(2024, 5, 6, 23, 30, tzinfo=UTC)
BUCKET = "unidata-nexrad-level3"


def _config(**option_updates: object) -> ObservationSourceConfig:
    options: dict[str, object] = {
        "radar_ids": ["KJAX", "KATL"],
        "download_attempts": 2,
        "download_retry_seconds": 0.0,
        "request_timeout_seconds": 12.0,
        "require_publication_time": True,
        "allow_partial_radars": True,
        "variables": ["UGRD", "VGRD"],
        "model_level_heights_msl_m": {"900": 1000, "1000": 100},
        "native_altitude_reference": "msl",
        "maximum_height_difference_m": 200,
        "maximum_rms_knots": 8,
        "include_rms_in_variance": False,
    }
    options.update(option_updates)
    return ObservationSourceConfig(
        source_id="nexrad_vwp",
        source_type="nexrad_vwp",
        representation=ObservationKind.POINT,
        variance_scale=0.2,
        assimilation_window=AssimilationWindowConfig(20, 10),
        options=options,
    )


def _entry(key: str, published: str, body: bytes) -> dict[str, object]:
    return {
        "name": f"{BUCKET}/{key}",
        "LastModified": published,
        "Size": len(body),
        "ETag": f'"etag-{key}"',
    }


class FakeStore:
    def __init__(
        self,
        entries: list[dict[str, object]],
        bodies: dict[str, bytes],
        *,
        fail_first_open: bool = False,
    ) -> None:
        self.entries = entries
        self.bodies = bodies
        self.fail_first_open = fail_first_open
        self.open_calls = 0
        self.prefixes: list[str] = []

    def ls(self, prefix: str, detail: bool = False) -> list[object]:
        self.prefixes.append(prefix)
        matches = [item for item in self.entries if str(item["name"]).startswith(prefix)]
        if detail:
            return matches
        return [str(item["name"]) for item in matches]

    def info(self, key: str) -> dict[str, object]:
        for item in self.entries:
            if item["name"] == key:
                return item
        raise FileNotFoundError(key)

    def open(self, key: str, mode: str = "rb") -> io.BytesIO:
        self.open_calls += 1
        if self.fail_first_open and self.open_calls == 1:
            raise OSError("temporary read failure")
        return io.BytesIO(self.bodies[key])


class NexradVwpTest(unittest.TestCase):
    def test_anonymous_s3_requests_have_bounded_waits(self) -> None:
        constructor_calls: list[dict[str, object]] = []

        class FakeS3FileSystem:
            def __init__(self, **kwargs: object) -> None:
                constructor_calls.append(kwargs)

        fake_module = SimpleNamespace(S3FileSystem=FakeS3FileSystem)
        with patch.dict(sys.modules, {"s3fs": fake_module}):
            filesystem = _create_anonymous_s3_filesystem(12.0)

        self.assertIsInstance(filesystem, FakeS3FileSystem)
        self.assertEqual(
            constructor_calls,
            [
                {
                    "anon": True,
                    "config_kwargs": {
                        "connect_timeout": 12.0,
                        "read_timeout": 12.0,
                        "retries": {"max_attempts": 0},
                    },
                }
            ],
        )

    def test_discovery_does_not_treat_connection_failure_as_missing_data(self) -> None:
        class OfflineStore(FakeStore):
            def ls(self, prefix: str, detail: bool = False) -> list[object]:
                self.prefixes.append(prefix)
                raise OSError("connection timed out")

        store = OfflineStore([], {})
        with self.assertRaisesRegex(OSError, "connection timed out"):
            find_nearest_vwp(
                store,
                ANALYSIS_TIME,
                radar_id="KJAX",
                before_minutes=20,
                after_minutes=0,
                availability_cutoff=ANALYSIS_TIME,
            )

    def test_download_stops_after_archive_connection_retries(self) -> None:
        class OfflineStore(FakeStore):
            def ls(self, prefix: str, detail: bool = False) -> list[object]:
                self.prefixes.append(prefix)
                raise OSError("connection timed out")

        store = OfflineStore([], {})
        with tempfile.TemporaryDirectory() as directory_name:
            with self.assertRaisesRegex(
                RuntimeError,
                "Check outbound HTTPS access",
            ):
                download_nexrad_vwp(ANALYSIS_TIME, directory_name, _config(), store)
        self.assertEqual(len(store.prefixes), 2)

    def test_official_key_parser(self) -> None:
        path = f"{BUCKET}/JAX_NVW_2024_05_06_23_29_59"
        self.assertEqual(_vad_radar_from_path(path), "JAX")
        self.assertEqual(
            _vad_time_from_path(path),
            datetime(2024, 5, 6, 23, 29, 59, tzinfo=UTC),
        )
        with self.assertRaisesRegex(ValueError, "NVW object key"):
            _vad_time_from_path("JAX_N0Q_2024_05_06_23_29_59")
        with self.assertRaisesRegex(ValueError, "Invalid timestamp"):
            _vad_time_from_path("JAX_NVW_2024_02_31_23_29_59")

    def test_discovery_rejects_products_published_after_causal_cutoff(self) -> None:
        old_key = "JAX_NVW_2024_05_06_23_25_00"
        nearest_but_late = "JAX_NVW_2024_05_06_23_29_00"
        body = b"native-level-iii"
        store = FakeStore(
            [
                _entry(old_key, "2024-05-06T23:28:00Z", body),
                _entry(nearest_but_late, "2024-05-06T23:31:00Z", body),
            ],
            {
                f"{BUCKET}/{old_key}": body,
                f"{BUCKET}/{nearest_but_late}": body,
            },
        )
        key, observed, published = find_nearest_vwp(
            store,
            ANALYSIS_TIME,
            radar_id="KJAX",
            before_minutes=20,
            after_minutes=10,
            availability_cutoff=ANALYSIS_TIME,
        )
        self.assertEqual(key, f"{BUCKET}/{old_key}")
        self.assertEqual(observed.minute, 25)
        self.assertEqual(published, datetime(2024, 5, 6, 23, 28, tzinfo=UTC))

    def test_discovery_requires_publication_metadata_when_configured(self) -> None:
        key = "JAX_NVW_2024_05_06_23_25_00"
        body = b"native"
        entry = _entry(key, "2024-05-06T23:28:00Z", body)
        del entry["LastModified"]
        store = FakeStore([entry], {f"{BUCKET}/{key}": body})
        with self.assertRaises(NexradVwpAvailabilityError):
            find_nearest_vwp(
                store,
                ANALYSIS_TIME,
                radar_id="JAX",
                before_minutes=20,
                after_minutes=0,
                availability_cutoff=ANALYSIS_TIME,
                require_publication_time=True,
            )
        result = find_nearest_vwp(
            store,
            ANALYSIS_TIME,
            radar_id="JAX",
            before_minutes=20,
            after_minutes=0,
            availability_cutoff=ANALYSIS_TIME,
            require_publication_time=False,
        )
        self.assertEqual(result[0], f"{BUCKET}/{key}")
        self.assertIsNone(result[2])

    def test_discovery_lists_both_dates_across_midnight(self) -> None:
        analysis = datetime(2024, 5, 7, 0, 2, tzinfo=UTC)
        key = "JAX_NVW_2024_05_06_23_59_00"
        body = b"native"
        store = FakeStore(
            [_entry(key, "2024-05-07T00:01:00Z", body)],
            {f"{BUCKET}/{key}": body},
        )
        find_nearest_vwp(
            store,
            analysis,
            radar_id="JAX",
            before_minutes=5,
            after_minutes=0,
            availability_cutoff=analysis,
        )
        self.assertIn(f"{BUCKET}/JAX_NVW_2024_05_06", store.prefixes)
        self.assertIn(f"{BUCKET}/JAX_NVW_2024_05_07", store.prefixes)

    def test_download_retries_atomically_and_writes_provenance(self) -> None:
        jax = "JAX_NVW_2024_05_06_23_25_00"
        atl = "ATL_NVW_2024_05_06_23_26_00"
        jax_body = b"JAX native Level III Product 48"
        atl_body = b"ATL native Level III Product 48"
        entries = [
            _entry(jax, "2024-05-06T23:28:00Z", jax_body),
            _entry(atl, "2024-05-06T23:29:00Z", atl_body),
        ]
        store = FakeStore(
            entries,
            {f"{BUCKET}/{jax}": jax_body, f"{BUCKET}/{atl}": atl_body},
            fail_first_open=True,
        )
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            asset = download_nexrad_vwp(
                ANALYSIS_TIME,
                directory,
                _config(),
                store,
                now=lambda: datetime(2024, 5, 6, 23, 35, tzinfo=UTC),
            )
            self.assertEqual(asset.radar_ids, ("KJAX", "KATL"))
            self.assertEqual(len(asset.paths), 2)
            self.assertGreaterEqual(store.open_calls, 3)
            self.assertFalse(any(directory.glob("*.part")))
            self.assertTrue(asset.manifest_path and asset.manifest_path.is_file())
            sidecar = asset.paths[0].with_name(asset.paths[0].name + ".provenance.json")
            provenance = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(provenance["schema"], "noaa-nexrad-level3-vwp-cache-v1")
            self.assertEqual(provenance["product_code"], 48)
            self.assertEqual(provenance["format"], "native binary NEXRAD Level III Product 48 (NVW)")
            self.assertEqual(provenance["publication_time"], "2024-05-06T23:28:00Z")

            cached_open_calls = store.open_calls
            cached = download_nexrad_vwp(ANALYSIS_TIME, directory, _config(), store)
            self.assertEqual(cached.paths, asset.paths)
            self.assertEqual(store.open_calls, cached_open_calls)
            self.assertEqual(
                find_local_vad(directory, ANALYSIS_TIME, _config()).paths,
                asset.paths,
            )

    def test_download_accepts_publication_before_delayed_cutoff(self) -> None:
        key = "JAX_NVW_2024_05_06_23_35_00"
        body = b"native"
        store = FakeStore(
            [_entry(key, "2024-05-06T23:40:00Z", body)],
            {f"{BUCKET}/{key}": body},
        )
        with tempfile.TemporaryDirectory() as directory_name:
            asset = download_nexrad_vwp(
                ANALYSIS_TIME,
                directory_name,
                _config(availability_cutoff_minutes_after_analysis=20),
                store,
            )
            self.assertEqual(asset.radar_ids, ("KJAX",))
            self.assertEqual(asset.observation_times[0].minute, 35)
            self.assertEqual(asset.publication_times[0].minute, 40)

    def test_partial_radar_policy_is_explicit(self) -> None:
        key = "JAX_NVW_2024_05_06_23_25_00"
        body = b"native"
        entries = [_entry(key, "2024-05-06T23:28:00Z", body)]
        store = FakeStore(entries, {f"{BUCKET}/{key}": body})
        with tempfile.TemporaryDirectory() as directory_name:
            partial = download_nexrad_vwp(
                ANALYSIS_TIME, directory_name, _config(), store
            )
            self.assertEqual(partial.radar_ids, ("KJAX",))
            manifest = json.loads(Path(partial.manifest_path or "").read_text())
            self.assertEqual(manifest["unavailable_radars"], ["KATL"])
        with tempfile.TemporaryDirectory() as directory_name:
            with self.assertRaises(NexradVwpAvailabilityError):
                download_nexrad_vwp(
                    ANALYSIS_TIME,
                    directory_name,
                    _config(allow_partial_radars=False),
                    store,
                )

    def test_explicit_path_asset_uses_verified_sidecar(self) -> None:
        key = "JAX_NVW_2024_05_06_23_25_00"
        with tempfile.TemporaryDirectory() as directory_name:
            path = Path(directory_name) / key
            path.write_bytes(b"native")
            path.with_name(path.name + ".provenance.json").write_text(
                json.dumps(
                    {
                        "schema": "noaa-nexrad-level3-vwp-cache-v1",
                        "object_key": f"{BUCKET}/{key}",
                        "radar_id": "KJAX",
                        "publication_time": "2024-05-06T23:28:00Z",
                        "retrieved_at": "2024-05-06T23:35:00Z",
                    }
                ),
                encoding="utf-8",
            )
            asset = vad_asset_from_path(path)
            self.assertEqual(asset.path, path)
            self.assertEqual(asset.radar_ids, ("KJAX",))
            self.assertEqual(asset.publication_times[0].minute, 28)

    def test_vad_table_parser_uses_native_units_and_rejects_bad_rows(self) -> None:
        pages = [
            """ALT U V W DIR SPD RMS DIV SRNG ELEV
  005 -4.0 4.9 NA 141 012 4.2 NA 5.67 0.5
  010 99.0 0.0 NA 270 010 2.0 NA 5.67 0.5
"""
        ]
        levels = _parse_vad_table(pages)
        self.assertEqual(len(levels), 1)
        self.assertAlmostEqual(levels[0].height_msl_m, 152.4)
        self.assertAlmostEqual(levels[0].u_wind_mps, -4.0)
        self.assertAlmostEqual(levels[0].rms_knots, 4.2)

    def test_preparation_maps_explicit_heights_filters_rms_and_normalizes(self) -> None:
        key = "JAX_NVW_2024_05_06_23_25_00"
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            path = directory / key
            path.write_bytes(b"native")
            asset = NexradVwpAsset(
                (path,),
                (f"{BUCKET}/{key}",),
                ("KJAX",),
                (datetime(2024, 5, 6, 23, 25, tzinfo=UTC),),
                (datetime(2024, 5, 6, 23, 28, tzinfo=UTC),),
                datetime(2024, 5, 6, 23, 35, tzinfo=UTC),
            )
            grid_path = directory / "grid.npz"
            np.savez(
                grid_path,
                lats=np.asarray([[30.0, 30.0], [31.0, 31.0]], dtype=np.float32),
                lons=np.asarray([[-82.0, -81.0], [-82.0, -81.0]], dtype=np.float32),
            )
            normalization_path = directory / "normalization.nc"
            stats = np.asarray(
                [np.zeros(20), np.full(20, 2), np.full(20, -100), np.full(20, 100)],
                dtype=np.float32,
            )
            xr.Dataset(
                {"UGRD": (("stat", "level"), stats), "VGRD": (("stat", "level"), stats)}
            ).to_netcdf(normalization_path)
            decoded = _DecodedVwp(
                "JAX",
                30.485,
                -81.702,
                50.0,
                datetime(2024, 5, 6, 23, 25, tzinfo=UTC),
                datetime(2024, 5, 6, 23, 28, tzinfo=UTC),
                (
                    NexradVwpLevel(980.0, -4.0, 6.0, 146.0, 14.0, 2.0),
                    NexradVwpLevel(110.0, 8.0, 0.0, 270.0, 16.0, 3.0),
                    NexradVwpLevel(100.0, 50.0, 0.0, 270.0, 97.0, 9.0),
                ),
            )
            output_path = directory / "observations.npz"
            with patch("observations.sources.nexrad_vwp._decode_vwp", return_value=decoded):
                observations = prepare_nexrad_vwp_observations(
                    asset,
                    ANALYSIS_TIME,
                    grid_path,
                    normalization_path,
                    output_path,
                    _config(radar_ids=["KJAX"], include_rms_in_variance=True),
                )
            expected_u, expected_v = rotate_earth_winds_to_hrrr_grid(
                [-4.0, 8.0], [6.0, 0.0], [-81.702, -81.702], grid_path
            )
            np.testing.assert_allclose(observations.values[pressure_channel("UGRD", 900)], [[expected_u[0] / 2.0]])
            np.testing.assert_allclose(observations.values[pressure_channel("UGRD", 1000)], [[expected_u[1] / 2.0]])
            np.testing.assert_allclose(observations.values[pressure_channel("VGRD", 900)], [[expected_v[0] / 2.0]])
            np.testing.assert_allclose(observations.values[pressure_channel("VGRD", 1000)], [[expected_v[1] / 2.0]])
            expected_variance = (2.0 * 0.514444 / 2.0) ** 2
            np.testing.assert_allclose(
                observations.variances[pressure_channel("UGRD", 900)],
                [[expected_variance]],
                rtol=1e-5,
            )
            self.assertTrue(output_path.is_file())
            self.assertEqual(
                observations.metadata.attributes["vertical_mapping"],
                "nearest_explicit_configured_model_level_height_msl",
            )

    def test_invalid_native_product_still_fails_explicitly(self) -> None:
        key = "JAX_NVW_2024_05_06_23_25_00"
        with tempfile.TemporaryDirectory() as directory_name:
            path = Path(directory_name) / key
            path.write_bytes(b"native")
            asset = NexradVwpAsset(
                (path,), (f"{BUCKET}/{key}",), ("KJAX",),
                (datetime(2024, 5, 6, 23, 25, tzinfo=UTC),),
                (datetime(2024, 5, 6, 23, 28, tzinfo=UTC),),
                datetime(2024, 5, 6, 23, 35, tzinfo=UTC),
            )
            with self.assertRaisesRegex(NexradVwpDecodingError, "Unable to decode"):
                prepare_nexrad_vwp_observations(
                    asset, ANALYSIS_TIME, Path(directory_name) / "grid.npz",
                    Path(directory_name) / "normalization.nc",
                    Path(directory_name) / "observations.npz", _config(radar_ids=["KJAX"]),
                )

    def test_source_shape_and_radar_configuration_are_validated(self) -> None:
        wrong = ObservationSourceConfig(
            source_id="nexrad_vwp",
            source_type="nexrad_vwp",
            representation=ObservationKind.DENSE,
            options={"radar_ids": ["KJAX"]},
        )
        with tempfile.TemporaryDirectory() as directory_name:
            with self.assertRaisesRegex(ValueError, "point representation"):
                download_nexrad_vwp(ANALYSIS_TIME, directory_name, wrong, FakeStore([], {}))
            with self.assertRaisesRegex(ValueError, "non-empty sequence"):
                download_nexrad_vwp(
                    ANALYSIS_TIME, directory_name, _config(radar_ids="KJAX"), FakeStore([], {})
                )


if __name__ == "__main__":
    unittest.main()
