"""Tests for multi-source observation retrieval and preparation."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from get_obs import _download_source, download_observations
from make_obs import _prepare_source, prepare_observations
from observations import DEFAULT_OBSERVATION_CONFIG, ObservationPipelineConfig
from observations.sources import (
    AscatAuthenticationError,
    AscatAvailabilityError,
    MadisAcarsAvailabilityError,
    MadisRadiosondeAvailabilityError,
    NdbcAvailabilityError,
)


class ObservationPipelineCliTest(unittest.TestCase):
    def test_download_log_lists_every_multifile_asset_path(self) -> None:
        default_config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        )
        mesonet_config = ObservationPipelineConfig(
            tuple(
                replace(source, enabled=source.source_id == "madis_mesonet")
                for source in default_config.sources
            )
        )
        paths = (Path("madis_1400.nc"), Path("madis_1500.nc"))
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch(
                    "get_obs.ObservationPipelineConfig.load_json",
                    return_value=mesonet_config,
                ),
                patch(
                    "get_obs._download_source",
                    return_value=SimpleNamespace(paths=paths, path=paths[0]),
                ),
                self.assertLogs("get_obs", level="INFO") as captured,
            ):
                download_observations(
                    "2024-05-06T16",
                    base_dir=directory,
                    config_path=DEFAULT_OBSERVATION_CONFIG,
                )

        messages = "\n".join(captured.output)
        self.assertIn("2 raw file(s)", messages)
        self.assertIn("madis_1400.nc", messages)
        self.assertIn("madis_1500.nc", messages)

    def test_downloads_all_enabled_sources_by_default(self) -> None:
        def fake_download(analysis_time, output_directory, source_config):
            return SimpleNamespace(
                path=Path(output_directory) / f"{source_config.source_id}.raw"
            )

        with tempfile.TemporaryDirectory() as directory:
            with patch("get_obs._download_source", side_effect=fake_download) as mocked:
                assets = download_observations(
                    "2024-05-06T23",
                    base_dir=directory,
                    config_path=DEFAULT_OBSERVATION_CONFIG,
                )

        self.assertEqual(
            set(assets),
            {
                "goes_abi",
                "mrms",
                "mrms_qpe",
                "metar",
                "madis_radiosonde",
                "madis_mesonet",
                "madis_acars",
                "madis_maritime",
                "madis_profiler",
                "ndbc",
                "nexrad_vwp",
                "ascat",
                "goes_winds",
            },
        )
        self.assertEqual(
            [call.args[2].source_id for call in mocked.call_args_list],
            [
                "goes_abi",
                "mrms",
                "mrms_qpe",
                "metar",
                "madis_radiosonde",
                "madis_mesonet",
                "madis_acars",
                "madis_maritime",
                "madis_profiler",
                "ndbc",
                "nexrad_vwp",
                "ascat",
                "goes_winds",
            ],
        )

    def test_optional_ndbc_unavailability_is_logged_without_traceback(self) -> None:
        def fake_download(analysis_time, output_directory, source_config):
            if source_config.source_id == "ndbc":
                raise NdbcAvailabilityError(
                    "No NDBC reports are inside the configured assimilation window."
                )
            return SimpleNamespace(
                path=Path(output_directory) / f"{source_config.source_id}.raw"
            )

        default_config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        )
        ndbc_config = ObservationPipelineConfig(
            tuple(
                replace(source, enabled=source.source_id == "ndbc")
                for source in default_config.sources
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "get_obs.ObservationPipelineConfig.load_json",
                return_value=ndbc_config,
            ), patch("get_obs._download_source", side_effect=fake_download), self.assertLogs(
                "get_obs", level="WARNING"
            ) as captured:
                assets = download_observations(
                    "2024-05-06T23",
                    base_dir=directory,
                    config_path=DEFAULT_OBSERVATION_CONFIG,
                )

        self.assertNotIn("ndbc", assets)
        messages = "\n".join(captured.output)
        self.assertIn("Skipping optional observation source ndbc", messages)
        self.assertIn("No NDBC reports are inside", messages)
        self.assertNotIn("Traceback", messages)

    def test_optional_ascat_missing_token_is_logged_without_traceback(self) -> None:
        default_config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        )
        ascat_config = ObservationPipelineConfig(
            tuple(
                replace(source, enabled=source.source_id == "ascat")
                for source in default_config.sources
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch(
                    "get_obs.ObservationPipelineConfig.load_json",
                    return_value=ascat_config,
                ),
                patch(
                    "get_obs._download_source",
                    side_effect=AscatAuthenticationError(
                        "Earthdata token file does not exist."
                    ),
                ),
                self.assertLogs("get_obs", level="WARNING") as captured,
            ):
                assets = download_observations(
                    "2024-05-06T23",
                    base_dir=directory,
                    config_path=DEFAULT_OBSERVATION_CONFIG,
                )

        self.assertNotIn("ascat", assets)
        messages = "\n".join(captured.output)
        self.assertIn("Skipping optional observation source ascat", messages)
        self.assertIn("Earthdata token file does not exist", messages)
        self.assertNotIn("Traceback", messages)

    def test_prepares_all_enabled_sources_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "make_obs.find_hrrr_grid_file", return_value=Path("grid.grib2")
            ), patch("make_obs._prepare_source") as mocked:
                output_paths = prepare_observations(
                    "normalization.nc",
                    "2024-05-06T23",
                    base_dir=directory,
                    output_dir=directory,
                    config_path=DEFAULT_OBSERVATION_CONFIG,
                )

        self.assertEqual(
            set(output_paths),
            {
                "goes_abi",
                "mrms",
                "mrms_qpe",
                "metar",
                "madis_radiosonde",
                "madis_mesonet",
                "madis_acars",
                "madis_maritime",
                "madis_profiler",
                "ndbc",
                "nexrad_vwp",
                "ascat",
                "goes_winds",
            },
        )
        self.assertEqual(
            [call.kwargs["source_config"].source_id for call in mocked.call_args_list],
            [
                "goes_abi",
                "mrms",
                "mrms_qpe",
                "metar",
                "madis_radiosonde",
                "madis_mesonet",
                "madis_acars",
                "madis_maritime",
                "madis_profiler",
                "ndbc",
                "nexrad_vwp",
                "ascat",
                "goes_winds",
            ],
        )
        self.assertTrue(
            all(
                call.kwargs["hrrr_grid_path"] == Path("grid.grib2")
                for call in mocked.call_args_list
            )
        )
        self.assertEqual(
            [path.name for path in output_paths.values()],
            [
                "goes_abi_obs.npz",
                "mrms_obs.npz",
                "mrms_qpe_obs.npz",
                "metar_obs.npz",
                "madis_radiosonde_obs.npz",
                "madis_mesonet_obs.npz",
                "madis_acars_obs.npz",
                "madis_maritime_obs.npz",
                "madis_profiler_obs.npz",
                "ndbc_obs.npz",
                "nexrad_vwp_obs.npz",
                "ascat_obs.npz",
                "goes_winds_obs.npz",
            ],
        )
        weights_by_source = {
            call.kwargs["source_config"].source_id: call.kwargs["weights_file"]
            for call in mocked.call_args_list
        }
        self.assertEqual(
            weights_by_source["goes_abi"],
            Path(directory) / "goes_to_hrrr_weights.nc",
        )
        self.assertEqual(
            weights_by_source["mrms"],
            Path(directory) / "mrms_to_hrrr_weights.nc",
        )
        self.assertEqual(
            weights_by_source["mrms_qpe"],
            Path(directory) / "mrms_qpe_to_hrrr_weights.nc",
        )
        self.assertIsNone(weights_by_source["metar"])

    def test_optional_acars_unavailability_is_logged_without_traceback(self) -> None:
        def fake_prepare(**kwargs):
            if kwargs["source_config"].source_id == "madis_acars":
                raise MadisAcarsAvailabilityError(
                    "No causally available MADIS ACARS reports passed selection."
                )

        default_config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        )
        acars_config = ObservationPipelineConfig(
            tuple(
                replace(source, enabled=source.source_id == "madis_acars")
                for source in default_config.sources
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch(
                    "make_obs.ObservationPipelineConfig.load_json",
                    return_value=acars_config,
                ),
                patch(
                    "make_obs.find_hrrr_grid_file",
                    return_value=Path("grid.grib2"),
                ),
                patch("make_obs._prepare_source", side_effect=fake_prepare),
                self.assertLogs("make_obs", level="WARNING") as captured,
            ):
                output_paths = prepare_observations(
                    "normalization.nc",
                    "2024-05-06T23",
                    base_dir=directory,
                    output_dir=directory,
                    config_path=DEFAULT_OBSERVATION_CONFIG,
                )

        self.assertNotIn("madis_acars", output_paths)
        messages = "\n".join(captured.output)
        self.assertIn("Skipping optional observation source madis_acars", messages)
        self.assertIn("No causally available MADIS ACARS", messages)
        self.assertNotIn("Traceback", messages)

    def test_optional_radiosonde_unavailability_is_logged_without_traceback(self) -> None:
        default_config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        )
        radiosonde_config = ObservationPipelineConfig(
            tuple(
                replace(source, enabled=source.source_id == "madis_radiosonde")
                for source in default_config.sources
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch(
                    "make_obs.ObservationPipelineConfig.load_json",
                    return_value=radiosonde_config,
                ),
                patch(
                    "make_obs.find_hrrr_grid_file",
                    return_value=Path("grid.grib2"),
                ),
                patch(
                    "make_obs._prepare_source",
                    side_effect=MadisRadiosondeAvailabilityError(
                        "No cached MADIS radiosonde files found."
                    ),
                ),
                self.assertLogs("make_obs", level="WARNING") as captured,
            ):
                output_paths = prepare_observations(
                    "normalization.nc",
                    "2024-05-06T23",
                    base_dir=directory,
                    output_dir=directory,
                    config_path=DEFAULT_OBSERVATION_CONFIG,
                )

        self.assertNotIn("madis_radiosonde", output_paths)
        messages = "\n".join(captured.output)
        self.assertIn(
            "Skipping optional observation source madis_radiosonde", messages
        )
        self.assertIn("No cached MADIS radiosonde files found", messages)
        self.assertNotIn("Traceback", messages)

    def test_optional_ascat_unavailability_removes_stale_output(self) -> None:
        def fake_prepare(**kwargs):
            if kwargs["source_config"].source_id == "ascat":
                raise AscatAvailabilityError(
                    "No ASCAT vectors are inside the HRRR domain."
                )

        default_config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        )
        ascat_config = ObservationPipelineConfig(
            tuple(
                replace(source, enabled=source.source_id == "ascat")
                for source in default_config.sources
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            stale_output = Path(directory) / "20240506" / "23" / "ascat_obs.npz"
            stale_output.parent.mkdir(parents=True)
            stale_output.write_bytes(b"stale")
            with (
                patch(
                    "make_obs.ObservationPipelineConfig.load_json",
                    return_value=ascat_config,
                ),
                patch(
                    "make_obs.find_hrrr_grid_file",
                    return_value=Path("grid.grib2"),
                ),
                patch("make_obs._prepare_source", side_effect=fake_prepare),
                self.assertLogs("make_obs", level="WARNING") as captured,
            ):
                output_paths = prepare_observations(
                    "normalization.nc",
                    "2024-05-06T23",
                    base_dir=directory,
                    output_dir=directory,
                    config_path=DEFAULT_OBSERVATION_CONFIG,
                )

            self.assertFalse(stale_output.exists())

        self.assertNotIn("ascat", output_paths)
        messages = "\n".join(captured.output)
        self.assertIn("Skipping optional observation source ascat", messages)
        self.assertIn("No ASCAT vectors are inside the HRRR domain", messages)
        self.assertNotIn("Traceback", messages)

    def test_optional_ndbc_missing_cache_is_skipped_without_traceback(self) -> None:
        def fake_prepare(**kwargs):
            if kwargs["source_config"].source_id == "ndbc":
                raise NdbcAvailabilityError(
                    "No cached NDBC response found for the analysis time."
                )

        default_config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        )
        ndbc_config = ObservationPipelineConfig(
            tuple(
                replace(source, enabled=source.source_id == "ndbc")
                for source in default_config.sources
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch(
                    "make_obs.ObservationPipelineConfig.load_json",
                    return_value=ndbc_config,
                ),
                patch(
                    "make_obs.find_hrrr_grid_file",
                    return_value=Path("grid.grib2"),
                ),
                patch("make_obs._prepare_source", side_effect=fake_prepare),
                self.assertLogs("make_obs", level="WARNING") as captured,
            ):
                output_paths = prepare_observations(
                    "normalization.nc",
                    "2024-05-06T23",
                    base_dir=directory,
                    output_dir=directory,
                    config_path=DEFAULT_OBSERVATION_CONFIG,
                )

        self.assertNotIn("ndbc", output_paths)
        messages = "\n".join(captured.output)
        self.assertIn("Skipping optional observation source ndbc", messages)
        self.assertIn("No cached NDBC response found", messages)
        self.assertNotIn("Traceback", messages)

    def test_explicit_source_limits_processing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "make_obs.find_hrrr_grid_file", return_value=Path("grid.grib2")
            ), patch("make_obs._prepare_source") as mocked:
                output_paths = prepare_observations(
                    "normalization.nc",
                    "2024-05-06T23",
                    source_ids=["mrms"],
                    base_dir=directory,
                    output_dir=directory,
                    config_path=DEFAULT_OBSERVATION_CONFIG,
                )

        self.assertEqual(set(output_paths), {"mrms"})
        self.assertEqual(mocked.call_count, 1)

    def test_metar_download_dispatch(self) -> None:
        config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        ).get_source("metar")
        expected = SimpleNamespace(path=Path("metar.json"))
        with patch("get_obs.download_metar_reports", return_value=expected) as mocked:
            actual = _download_source(
                SimpleNamespace(), Path("raw"), config
            )
        self.assertIs(actual, expected)
        mocked.assert_called_once()

    def test_mrms_qpe_dispatch(self) -> None:
        config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        ).get_source("mrms_qpe")
        expected = SimpleNamespace(path=Path("qpe.grib2.gz"))
        with patch(
            "get_obs.download_nearest_mrms_qpe", return_value=expected
        ) as downloaded:
            self.assertIs(
                _download_source(SimpleNamespace(), Path("raw"), config), expected
            )
            downloaded.assert_called_once()
        with patch(
            "make_obs.mrms_qpe_asset_from_path", return_value=expected
        ), patch("make_obs.prepare_mrms_qpe_observations") as prepared:
            _prepare_source(
                source_config=config,
                analysis_time=SimpleNamespace(),
                input_directory=Path("raw"),
                output_path=Path("mrms_qpe_obs.npz"),
                hrrr_grid_path=Path("grid.npz"),
                normalization_file=Path("normalization.nc"),
                raw_file=Path("explicit.grib2.gz"),
                weights_file=None,
            )
        self.assertIs(prepared.call_args.kwargs["asset"], expected)

    def test_metar_preparation_dispatch(self) -> None:
        config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        ).get_source("metar")
        asset = SimpleNamespace(path=Path("metar.json"))
        with patch("make_obs.metar_asset_from_path", return_value=asset), patch(
            "make_obs.prepare_metar_observations"
        ) as mocked:
            _prepare_source(
                source_config=config,
                analysis_time=SimpleNamespace(),
                input_directory=Path("raw"),
                output_path=Path("metar_obs.npz"),
                hrrr_grid_path=Path("grid.npz"),
                normalization_file=Path("normalization.nc"),
                raw_file=Path("explicit.json"),
                weights_file=None,
            )
        self.assertIs(mocked.call_args.kwargs["asset"], asset)

    def test_madis_acars_download_dispatch(self) -> None:
        config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        ).get_source("madis_acars")
        expected = SimpleNamespace(path=Path("madis_acars.nc"))
        with patch("get_obs.download_madis_acars", return_value=expected) as mocked:
            actual = _download_source(SimpleNamespace(), Path("raw"), config)
        self.assertIs(actual, expected)
        mocked.assert_called_once()

    def test_madis_acars_preparation_dispatch(self) -> None:
        config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        ).get_source("madis_acars")
        asset = SimpleNamespace(path=Path("madis_acars.nc"))
        with patch("make_obs.madis_acars_asset_from_path", return_value=asset), patch(
            "make_obs.prepare_madis_acars_observations"
        ) as mocked:
            _prepare_source(
                source_config=config,
                analysis_time=SimpleNamespace(),
                input_directory=Path("raw"),
                output_path=Path("madis_acars_obs.npz"),
                hrrr_grid_path=Path("grid.npz"),
                normalization_file=Path("normalization.nc"),
                raw_file=Path("explicit.nc"),
                weights_file=None,
            )
        self.assertIs(mocked.call_args.kwargs["asset"], asset)

    def test_goes_winds_download_dispatch(self) -> None:
        config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        ).get_source("goes_winds")
        expected = SimpleNamespace(path=Path("goes_winds.nc"))
        with patch("get_obs.download_goes_winds", return_value=expected) as mocked:
            actual = _download_source(SimpleNamespace(), Path("raw"), config)
        self.assertIs(actual, expected)
        mocked.assert_called_once()

    def test_goes_winds_preparation_dispatch(self) -> None:
        config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        ).get_source("goes_winds")
        asset = SimpleNamespace(path=Path("goes_winds.nc"))
        with patch("make_obs.goes_winds_asset_from_path", return_value=asset), patch(
            "make_obs.prepare_goes_winds_observations"
        ) as mocked:
            _prepare_source(
                source_config=config,
                analysis_time=SimpleNamespace(),
                input_directory=Path("raw"),
                output_path=Path("goes_winds_obs.npz"),
                hrrr_grid_path=Path("grid.npz"),
                normalization_file=Path("normalization.nc"),
                raw_file=Path("explicit.nc"),
                weights_file=None,
            )
        self.assertIs(mocked.call_args.kwargs["asset"], asset)

    def test_madis_profiler_dispatch(self) -> None:
        config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        ).get_source("madis_profiler")
        expected = SimpleNamespace(path=Path("madis_profiler.nc"))
        with patch("get_obs.download_madis_profiler", return_value=expected) as mocked:
            self.assertIs(_download_source(SimpleNamespace(), Path("raw"), config), expected)
            mocked.assert_called_once()
        with patch("make_obs.madis_profiler_asset_from_path", return_value=expected), patch(
            "make_obs.prepare_madis_profiler_observations"
        ) as prepared:
            _prepare_source(
                source_config=config, analysis_time=SimpleNamespace(),
                input_directory=Path("raw"), output_path=Path("profiler_obs.npz"),
                hrrr_grid_path=Path("grid.npz"), normalization_file=Path("normalization.nc"),
                raw_file=Path("explicit.nc"), weights_file=None,
            )
        self.assertIs(prepared.call_args.kwargs["asset"], expected)

    def test_ascat_dispatch(self) -> None:
        config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        ).get_source("ascat")
        expected = SimpleNamespace(path=Path("ascat.nc"))
        with patch("get_obs.download_ascat_observations", return_value=expected) as mocked:
            self.assertIs(_download_source(SimpleNamespace(), Path("raw"), config), expected)
            mocked.assert_called_once()
        with patch("make_obs.ascat_asset_from_path", return_value=expected), patch(
            "make_obs.prepare_ascat_observations"
        ) as prepared:
            _prepare_source(
                source_config=config, analysis_time=SimpleNamespace(),
                input_directory=Path("raw"), output_path=Path("ascat_obs.npz"),
                hrrr_grid_path=Path("grid.npz"), normalization_file=Path("normalization.nc"),
                raw_file=Path("explicit.nc"), weights_file=None,
            )
        self.assertIs(prepared.call_args.kwargs["asset"], expected)

    def test_madis_maritime_dispatch(self) -> None:
        config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        ).get_source("madis_maritime")
        expected = SimpleNamespace(path=Path("madis_maritime.nc"))
        with patch("get_obs.download_madis_maritime", return_value=expected) as mocked:
            self.assertIs(_download_source(SimpleNamespace(), Path("raw"), config), expected)
            mocked.assert_called_once()
        with patch("make_obs.madis_maritime_asset_from_path", return_value=expected), patch(
            "make_obs.prepare_madis_maritime_observations"
        ) as prepared:
            _prepare_source(
                source_config=config, analysis_time=SimpleNamespace(),
                input_directory=Path("raw"), output_path=Path("madis_maritime_obs.npz"),
                hrrr_grid_path=Path("grid.npz"), normalization_file=Path("normalization.nc"),
                raw_file=Path("explicit.nc"), weights_file=None,
            )
        self.assertIs(prepared.call_args.kwargs["asset"], expected)


if __name__ == "__main__":
    unittest.main()
