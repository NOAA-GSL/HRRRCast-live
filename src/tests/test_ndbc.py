"""Focused tests for official NOAA NDBC surface observation ingestion."""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import URLError

import numpy as np
import xarray as xr

from observations.config import AssimilationWindowConfig, ObservationSourceConfig
from observations.schema import ObservationKind, PointObservationSet
from observations.sources.ndbc import (
    NdbcAsset,
    NdbcAvailabilityError,
    download_ndbc_observations,
    find_local_ndbc_observations,
    ndbc_asset_from_path,
    parse_ndbc_realtime,
    parse_ndbc_station_list,
    prepare_ndbc_observations,
    select_ndbc_reports,
    wind_components,
)


UTC = timezone.utc
ANALYSIS_TIME = datetime(2024, 5, 6, 23, 30, tzinfo=UTC)
STATIONS_XML = b"""<?xml version="1.0"?>
<stations created="test">
  <station id="41001" lat="34.70" lon="-72.70" name="East Hatteras" owner="NDBC" type="buoy" />
  <station id="46001" lat="56.30" lon="-148.00" name="Outside" owner="NDBC" type="buoy" />
</stations>
"""
STANDARD_DATA = b"""#YY MM DD hh mm WDIR WSPD GST WVHT DPD APD MWD PRES ATMP WTMP DEWP
#yr mo dy hr mn degT m/s m/s m sec sec degT hPa degC degC degC
2024 05 06 23 50 180 9.0 11.0 MM MM MM MM 1007.1 22.0 20.0 18.0
2024 05 06 23 40 270 10.0 12.0 MM MM MM MM 1006.5 20.0 19.0 15.0
2024 05 06 23 20 090 5.0 7.0 MM MM MM MM 1005.0 19.0 18.0 14.0
2024 05 06 22 40 000 2.0 3.0 MM MM MM MM 1004.0 18.0 17.0 13.0
"""
EXPLICIT_SLP_DATA = b"""#YY MM DD hh mm WDIR WSPD SLP ATMP DEWP
#yr mo dy hr mn degT m/s hPa degC degC
2024 05 06 23 40 270 10.0 1001.5 20.0 15.0
"""


def _config(**option_updates: object) -> ObservationSourceConfig:
    options: dict[str, object] = {
        "station_list_endpoint": "https://www.ndbc.noaa.gov/activestations.xml",
        "endpoint": "https://www.ndbc.noaa.gov/data/realtime2",
        "historical_endpoint": "https://www.ndbc.noaa.gov/data/historical/stdmet",
        "historical_fallback_enabled": True,
        "realtime_retention_days": 45,
        "realtime_download_workers": 2,
        "historical_download_workers": 2,
        "bbox": [20.0, -130.0, 55.0, -60.0],
        "variables": ["T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA"],
        "error_stddevs": {
            "T2M": 1.0,
            "D2M": 1.5,
            "UGRD10M": 2.0,
            "VGRD10M": 2.0,
            "MSLMA": 100.0,
        },
        "surface_level": 20.0,
        "download_attempts": 2,
        "download_retry_seconds": 0.0,
        "request_timeout_seconds": 5.0,
    }
    options.update(option_updates)
    return ObservationSourceConfig(
        source_id="ndbc",
        source_type="ndbc",
        representation=ObservationKind.POINT,
        assimilation_window=AssimilationWindowConfig(20, 20),
        options=options,
    )


def _write_normalization(path: Path) -> None:
    xr.Dataset(
        {
            "T2M": ("stat", np.asarray([280.0, 5.0], np.float32)),
            "D2M": ("stat", np.asarray([275.0, 5.0], np.float32)),
            "UGRD10M": ("stat", np.asarray([0.0, 2.0], np.float32)),
            "VGRD10M": ("stat", np.asarray([0.0, 2.0], np.float32)),
            "MSLMA": ("stat", np.asarray([100000.0, 1000.0], np.float32)),
        }
    ).to_netcdf(path, engine="scipy")


def _write_cache(path: Path, reports: list[dict[str, object]]) -> NdbcAsset:
    retrieved_at = datetime(2024, 5, 7, 0, 0, tzinfo=UTC)
    path.write_text(
        json.dumps(
            {
                "schema": "noaa-ndbc-surface-cache-v1",
                "provider": "NOAA National Data Buoy Center",
                "station_list_url": "https://www.ndbc.noaa.gov/activestations.xml",
                "data_endpoint": "https://www.ndbc.noaa.gov/data/realtime2",
                "request_urls": ["https://www.ndbc.noaa.gov/data/realtime2/41001h.txt"],
                "retrieved_at": "2024-05-07T00:00:00Z",
                "analysis_time": "2024-05-06T23:30:00Z",
                "reports": reports,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return NdbcAsset(path, "https://www.ndbc.noaa.gov/activestations.xml", retrieved_at)


class NdbcTest(unittest.TestCase):
    def test_realtime_station_files_are_downloaded_concurrently(self) -> None:
        stations = b"""<?xml version="1.0"?>
<stations>
  <station id="41001" lat="34.70" lon="-72.70" />
  <station id="41002" lat="32.10" lon="-75.20" />
</stations>
"""
        station_requests = threading.Barrier(2)

        def get(url: str, *_: object) -> bytes:
            if url.endswith(".xml"):
                return stations
            station_requests.wait(timeout=2.0)
            return STANDARD_DATA

        with tempfile.TemporaryDirectory() as directory_name:
            asset = download_ndbc_observations(
                ANALYSIS_TIME,
                directory_name,
                _config(realtime_download_workers=2),
                http_get=get,
                now=lambda: datetime(2024, 5, 7, tzinfo=UTC),
            )
            payload = json.loads(asset.path.read_text())

        self.assertEqual(payload["stations_considered"], 2)
        self.assertEqual(payload["stations_with_data"], 2)

    def test_station_list_parses_xml_and_text(self) -> None:
        stations = parse_ndbc_station_list(STATIONS_XML)
        self.assertEqual(stations[0]["station_id"], "41001")
        self.assertAlmostEqual(stations[0]["latitude"], 34.7)
        text = parse_ndbc_station_list("# id lat lon\n41002,32.1,-75.2,South\n")
        self.assertEqual(text[0]["name"], "South")

    def test_realtime_parser_units_and_sea_level_pressure(self) -> None:
        station = {"station_id": "41001", "latitude": 34.7, "longitude": -72.7}
        reports = parse_ndbc_realtime(STANDARD_DATA, station)
        self.assertEqual(len(reports), 4)
        self.assertEqual(reports[1]["observation_time"], "2024-05-06T23:40:00Z")
        self.assertEqual(reports[1]["WSPD"], "10.0")
        self.assertEqual(reports[1]["sea_level_pressure_hpa"], "1006.5")
        self.assertEqual(reports[1]["sea_level_pressure_source_column"], "PRES")

        explicit = parse_ndbc_realtime(EXPLICIT_SLP_DATA, station)[0]
        self.assertEqual(explicit["sea_level_pressure_source_column"], "SLP")
        self.assertEqual(explicit["sea_level_pressure_hpa"], "1001.5")

        filtered = parse_ndbc_realtime(
            STANDARD_DATA,
            station,
            start_time=datetime(2024, 5, 6, 23, 30, tzinfo=UTC),
            end_time=datetime(2024, 5, 6, 23, 45, tzinfo=UTC),
        )
        self.assertEqual(
            [report["observation_time"] for report in filtered],
            ["2024-05-06T23:40:00Z"],
        )

    def test_wind_components_use_meters_per_second(self) -> None:
        u_west, v_west = wind_components(10.0, 270.0) or (np.nan, np.nan)
        self.assertAlmostEqual(u_west, 10.0)
        self.assertAlmostEqual(v_west, 0.0, places=6)
        self.assertEqual(wind_components(0.0, "MM"), (0.0, 0.0))
        self.assertIsNone(wind_components(101.0, 90.0))

    def test_selection_is_nearest_per_station_with_earlier_tie_break(self) -> None:
        station = {"station_id": "41001", "latitude": 34.7, "longitude": -72.7}
        reports = parse_ndbc_realtime(STANDARD_DATA, station)
        selected = select_ndbc_reports(reports, ANALYSIS_TIME, _config())
        self.assertEqual(len(selected), 1)
        # 23:20 and 23:40 are equally close to 23:30, so the earlier one wins.
        self.assertEqual(selected[0]["observation_time"], "2024-05-06T23:20:00Z")

    def test_download_retries_writes_atomic_provenance_and_reuses_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            station_attempts = 0

            def get(url: str, timeout: float, user_agent: str) -> bytes:
                nonlocal station_attempts
                self.assertEqual(timeout, 5.0)
                self.assertIn("NDBC", user_agent)
                if url.endswith("activestations.xml"):
                    return STATIONS_XML
                station_attempts += 1
                if station_attempts == 1:
                    raise URLError("temporary")
                return STANDARD_DATA

            asset = download_ndbc_observations(
                ANALYSIS_TIME,
                directory,
                _config(),
                http_get=get,
                now=lambda: datetime(2024, 5, 7, tzinfo=UTC),
            )
            self.assertTrue(asset.path.is_file())
            self.assertEqual(station_attempts, 2)
            self.assertFalse(any(directory.glob("*.part")))
            payload = json.loads(asset.path.read_text())
            self.assertEqual(payload["schema"], "noaa-ndbc-surface-cache-v1")
            self.assertEqual(payload["stations_considered"], 1)
            self.assertIn("sea-level pressure", payload["pressure_policy"])

            cached = download_ndbc_observations(
                ANALYSIS_TIME,
                directory,
                _config(),
                http_get=lambda *_: self.fail("valid cache should avoid HTTP"),
            )
            self.assertEqual(cached.path, asset.path)
            self.assertEqual(
                find_local_ndbc_observations(directory, ANALYSIS_TIME, _config()).path,
                asset.path,
            )
            self.assertEqual(ndbc_asset_from_path(asset.path).path, asset.path)

    def test_download_raises_when_no_report_is_in_window(self) -> None:
        old = STANDARD_DATA.replace(b"2024 05 06", b"2024 05 05")

        def get(url: str, *_: object) -> bytes:
            return STATIONS_XML if url.endswith(".xml") else old

        with tempfile.TemporaryDirectory() as directory_name:
            with self.assertRaises(NdbcAvailabilityError):
                download_ndbc_observations(
                    ANALYSIS_TIME, directory_name, _config(), http_get=get
                )

    def test_local_discovery_reports_missing_cache_as_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            with self.assertRaisesRegex(
                NdbcAvailabilityError,
                "No cached NDBC response found",
            ):
                find_local_ndbc_observations(
                    directory_name,
                    ANALYSIS_TIME,
                    _config(),
                )

    def test_download_falls_back_to_gzipped_historical_data(self) -> None:
        recent = STANDARD_DATA.replace(b"2024 05 06", b"2026 12 13")
        requested: list[str] = []

        def get(url: str, *_: object) -> bytes:
            requested.append(url)
            if url.endswith(".xml"):
                return STATIONS_XML
            if "/realtime2/" in url:
                return recent
            self.assertTrue(url.endswith("/41001h2024.txt.gz"))
            return gzip.compress(STANDARD_DATA)

        with tempfile.TemporaryDirectory() as directory_name:
            asset = download_ndbc_observations(
                ANALYSIS_TIME,
                directory_name,
                _config(),
                http_get=get,
                now=lambda: datetime(2024, 5, 7, tzinfo=UTC),
            )

            payload = json.loads(asset.path.read_text())
            self.assertEqual(payload["retrieval_mode"], "historical")
            self.assertIn(
                "https://www.ndbc.noaa.gov/data/historical/stdmet/41001h2024.txt.gz",
                requested,
            )
            self.assertEqual(
                select_ndbc_reports(payload["reports"], ANALYSIS_TIME, _config())[0][
                    "observation_time"
                ],
                "2024-05-06T23:20:00Z",
            )

    def test_old_analysis_skips_realtime_and_filters_annual_rows(self) -> None:
        requested: list[str] = []

        def get(url: str, *_: object) -> bytes:
            requested.append(url)
            if url.endswith(".xml"):
                return STATIONS_XML
            self.assertNotIn("/realtime2/", url)
            return gzip.compress(STANDARD_DATA)

        with tempfile.TemporaryDirectory() as directory_name:
            asset = download_ndbc_observations(
                ANALYSIS_TIME,
                directory_name,
                _config(),
                http_get=get,
                now=lambda: datetime(2026, 12, 13, tzinfo=UTC),
            )

            payload = json.loads(asset.path.read_text())
            self.assertEqual(payload["retrieval_mode"], "historical")
            self.assertEqual(len(payload["reports"]), 1)
            self.assertFalse(any("/realtime2/" in url for url in requested))

    def test_prepare_normalizes_variances_projects_and_maps_pres(self) -> None:
        station = {"station_id": "41001", "latitude": 34.7, "longitude": -72.7}
        standard = parse_ndbc_realtime(STANDARD_DATA, station)
        explicit = parse_ndbc_realtime(EXPLICIT_SLP_DATA, station)
        # Different station allows both records to survive per-station selection.
        explicit[0]["station_id"] = "41002"
        explicit[0]["latitude"] = 32.1
        explicit[0]["longitude"] = -75.2
        reports = standard + explicit

        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            asset = _write_cache(directory / "ndbc.json", reports)
            normalization = directory / "normalization.nc"
            output = directory / "prepared.npz"
            _write_normalization(normalization)
            coordinates = np.asarray([[10.25, 20.5], [11.5, 21.75]], dtype=np.float64)
            with (
                patch(
                    "observations.sources.ndbc.load_hrrr_grid",
                    return_value=(np.zeros((2, 2)), np.zeros((2, 2))),
                ),
                patch(
                    "observations.sources.ndbc.lat_lon_to_hrrr_fractional_coordinates",
                    return_value=(coordinates, np.ones(2, dtype=bool)),
                ),
            ):
                result = prepare_ndbc_observations(
                    asset,
                    ANALYSIS_TIME,
                    directory / "grid.npz",
                    normalization,
                    output,
                    _config(),
                )

            self.assertTrue(output.is_file())
            restored = PointObservationSet.load_npz(output)
            self.assertEqual(restored.channels, (121, 123, 124, 125, 128))
            # Both NOAA PRES and explicit SLP are documented sea-level pressure.
            self.assertEqual(result.values[123].shape, (1, 2))
            self.assertEqual(result.values[121].shape, (1, 2))
            np.testing.assert_allclose(result.values[121], [[0.5, 0.15]], atol=1e-6)
            # The nearest 41001 report is 5 m/s from 90 degrees (u=-5), while
            # 41002 is 10 m/s from 270 degrees (u=+10); normalize by std=2.
            np.testing.assert_allclose(result.values[124], [[-2.5, 5.0]], atol=1e-6)
            np.testing.assert_allclose(result.variances[123], [[0.04, 0.04]])
            np.testing.assert_allclose(result.variances[121], [[0.01, 0.01]])
            np.testing.assert_allclose(
                result.locations[121],
                [[10.25, 20.5, 20.0], [11.5, 21.75, 20.0]],
            )
            attributes = result.metadata.attributes
            self.assertIn("sea-level pressure", attributes["pressure_policy"])
            self.assertEqual(
                [record["source_field"] for record in attributes["records_by_channel"]["121"]],
                ["PRES", "SLP"],
            )
            self.assertIn("observation times but not receipt times", attributes["causality_note"])

    def test_prepare_rejects_bad_physical_error_and_source_shape(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            asset = _write_cache(directory / "ndbc.json", [])
            bad = _config(error_stddevs={"T2M": -1.0})
            with self.assertRaisesRegex(ValueError, "missing error stddevs"):
                prepare_ndbc_observations(
                    asset,
                    ANALYSIS_TIME,
                    directory / "grid.npz",
                    directory / "normalization.nc",
                    directory / "output.npz",
                    bad,
                )

        wrong = ObservationSourceConfig(
            source_id="ndbc",
            source_type="ndbc",
            representation=ObservationKind.DENSE,
            options={},
        )
        with tempfile.TemporaryDirectory() as directory_name:
            with self.assertRaisesRegex(ValueError, "point representation"):
                download_ndbc_observations(ANALYSIS_TIME, directory_name, wrong)


if __name__ == "__main__":
    unittest.main()
