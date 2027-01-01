"""Tests for canonical observation schemas and configuration."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import gzip

import numpy as np
import xarray as xr

from observations import (
    AssimilationWindowConfig,
    DEFAULT_OBSERVATION_CONFIG,
    DenseObservationSet,
    lat_lon_to_hrrr_fractional_coordinates,
    match_longitude_convention,
    ObservationMetadata,
    ObservationPipelineConfig,
    ObservationSourceConfig,
    ObservationKind,
    PointObservationSet,
    pressure_channel,
    pressure_channel_components,
    regrid_masked,
    surface_channel,
    surface_channel_indices,
)
from observations.sources import (
    MadisRadiosondeAsset,
    MadisRadiosondeAvailabilityError,
    MetarAsset,
    MetarAvailabilityError,
    MrmsQpeAsset,
    classify_reflectivity,
    classify_qpe,
    download_metar_reports,
    download_madis_radiosondes,
    find_local_madis_radiosondes,
    find_nearest_product,
    find_nearest_scan,
    geostationary_lat_lon,
    mrms_time_from_path,
    operational_satellite,
    prepare_metar_observations,
    prepare_madis_radiosonde_observations,
    prepare_mrms_qpe_observations,
    scan_start_from_path,
    select_metar_reports,
    wind_components,
)
from observations.sources._availability import availability_cutoff
from observations.sources.metar import _physical_values, _visibility_meters


MODEL_PRESSURE_LEVELS = [
    200, 300, 350, 400, 450, 500, 550, 600, 650, 700,
    750, 800, 825, 850, 875, 900, 925, 950, 975, 1000,
]


class ObservationChannelLayoutTest(unittest.TestCase):
    def test_surface_channels_are_derived_from_variable_names(self) -> None:
        self.assertEqual(surface_channel("MSLMA"), 121)
        self.assertEqual(surface_channel("T2M"), 123)
        self.assertEqual(
            surface_channel_indices(("UGRD10M", "VGRD10M")),
            {"UGRD10M": 124, "VGRD10M": 125},
        )

    def test_pressure_channels_are_derived_from_name_and_level(self) -> None:
        self.assertEqual(pressure_channel("UGRD", 200), 0)
        self.assertEqual(pressure_channel("SPFH", 1000), 119)

    def test_pressure_channel_components_round_trip(self) -> None:
        channel = pressure_channel("TMP", 700)
        variable, level_index = pressure_channel_components(channel)
        self.assertEqual(variable, "TMP")
        self.assertEqual(level_index, 9)
        with self.assertRaises(ValueError):
            pressure_channel_components(-1)

    def test_unknown_variables_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown model surface variable"):
            surface_channel("NOT_A_MODEL_VARIABLE")


class ObservationSchemaTest(unittest.TestCase):
    def setUp(self) -> None:
        self.metadata = ObservationMetadata(
            source_id="test_source",
            analysis_time=datetime(2024, 5, 6, 23, tzinfo=timezone.utc),
            observation_time=datetime(2024, 5, 6, 22, 55, tzinfo=timezone.utc),
            grid_id="hrrr-conus",
            attributes={"producer": "test"},
        )

    def test_point_npz_round_trip(self) -> None:
        observations = PointObservationSet(
            metadata=self.metadata,
            locations={2: np.asarray([[1.5, 3.0, 0.5]], dtype=np.float32)},
            values={2: np.asarray([[0.25]], dtype=np.float32)},
            variances={2: np.asarray(0.1, dtype=np.float32)},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "point_obs.npz"
            observations.save_npz(path)
            restored = PointObservationSet.load_npz(path)

        self.assertEqual(restored.channels, (2,))
        self.assertEqual(restored.metadata.source_id, "test_source")
        np.testing.assert_array_equal(restored.locations[2], observations.locations[2])
        np.testing.assert_array_equal(restored.values[2], observations.values[2])
        np.testing.assert_array_equal(restored.variances[2], observations.variances[2])

    def test_point_npz_omits_unavailable_variances(self) -> None:
        observations = PointObservationSet(
            metadata=self.metadata,
            locations={2: np.asarray([[1.5, 3.0, 0.5]], dtype=np.float32)},
            values={2: np.asarray([[0.25]], dtype=np.float32)},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "point_obs.npz"
            observations.save_npz(path)
            with np.load(path, allow_pickle=False) as archive:
                self.assertFalse(any(key.startswith("variances_") for key in archive.files))
            restored = PointObservationSet.load_npz(path)

        self.assertIsNone(restored.variances)

    def test_dense_npz_round_trip_preserves_mask(self) -> None:
        values = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
        mask = np.ones((1, 2, 3, 1), dtype=bool)
        mask[:, 0, 0, :] = False
        values[:, 0, 0, :] = np.nan
        observations = DenseObservationSet(
            metadata=self.metadata,
            values=values,
            variances=np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
            valid_mask=mask,
            latitudes=np.ones((2, 3), dtype=np.float32),
            longitudes=np.full((2, 3), -100.0, dtype=np.float32),
            quality=np.full((1, 2, 3, 1), 0.75, dtype=np.float32),
            observation_age_minutes=np.asarray(5.0, dtype=np.float32),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dense_obs.npz"
            observations.save_npz(path)
            restored = DenseObservationSet.load_npz(path)

        self.assertEqual(restored.valid_mask.shape, (1, 2, 3, 1))
        np.testing.assert_array_equal(restored.valid_mask, observations.valid_mask)
        np.testing.assert_array_equal(restored.values, observations.values)
        np.testing.assert_array_equal(restored.variances, observations.variances)
        np.testing.assert_array_equal(restored.quality, observations.quality)
        np.testing.assert_array_equal(
            restored.observation_age_minutes,
            observations.observation_age_minutes,
        )

    def test_dense_rejects_nonpositive_variance_at_valid_pixel(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            DenseObservationSet(
                metadata=self.metadata,
                values=np.zeros((1, 2, 2, 1), dtype=np.float32),
                variances=0.0,
            )

    def test_dense_npz_omits_unavailable_variances(self) -> None:
        observations = DenseObservationSet(
            metadata=self.metadata,
            values=np.zeros((1, 2, 2, 1), dtype=np.float32),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dense_obs.npz"
            observations.save_npz(path)
            with np.load(path, allow_pickle=False) as archive:
                self.assertNotIn("variances", archive.files)
            restored = DenseObservationSet.load_npz(path)

        self.assertIsNone(restored.variances)


class ObservationConfigTest(unittest.TestCase):
    def test_default_configuration_is_valid(self) -> None:
        config = ObservationPipelineConfig.load_json(DEFAULT_OBSERVATION_CONFIG)
        goes = config.get_source("goes_abi")
        mrms = config.get_source("mrms")
        mrms_qpe = config.get_source("mrms_qpe")
        metar = config.get_source("metar")
        acars = config.get_source("madis_acars")
        profiler = config.get_source("madis_profiler")
        nexrad_vwp = config.get_source("nexrad_vwp")
        goes_winds = config.get_source("goes_winds")

        self.assertTrue(goes.enabled)
        self.assertEqual(goes.representation.value, "dense")
        self.assertEqual(goes.variance_scale, 0.2)
        self.assertEqual(goes.guidance_scale, 0.1)
        self.assertEqual(goes.options["bands"], list(range(7, 17)))
        self.assertTrue(mrms.enabled)
        self.assertEqual(mrms.source_type, "mrms")
        self.assertEqual(mrms.representation.value, "dense")
        self.assertEqual(mrms.assimilation_window.after_minutes, 15)
        self.assertEqual(
            mrms.options["availability_cutoff_minutes_after_analysis"], 30
        )
        self.assertEqual(
            mrms.options["product"], "MergedReflectivityQCComposite_00.50"
        )
        self.assertTrue(mrms_qpe.enabled)
        self.assertEqual(mrms_qpe.source_type, "mrms_qpe")
        self.assertEqual(mrms_qpe.representation.value, "dense")
        self.assertEqual(
            mrms_qpe.options["product"], "RadarOnly_QPE_01H_00.00"
        )
        self.assertEqual(
            nexrad_vwp.options["availability_cutoff_minutes_after_analysis"],
            30,
        )
        self.assertEqual(goes_winds.assimilation_window.before_minutes, 60)
        self.assertEqual(
            {
                source.source_id: (
                    source.assimilation_window.before_minutes,
                    source.assimilation_window.after_minutes,
                )
                for source in config.sources
            },
            {
                "goes_abi": (15, 15),
                "mrms": (15, 15),
                "mrms_qpe": (15, 15),
                "metar": (75, 30),
                "madis_radiosonde": (120, 30),
                "madis_mesonet": (75, 30),
                "madis_acars": (90, 30),
                "madis_maritime": (75, 30),
                "madis_profiler": (60, 30),
                "ndbc": (75, 30),
                "nexrad_vwp": (15, 15),
                "ascat": (180, 30),
                "goes_winds": (60, 30),
            },
        )
        self.assertEqual(
            {source.source_id for source in config.enabled_sources},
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
        self.assertTrue(metar.enabled)
        self.assertEqual(metar.source_type, "awc_metar")
        self.assertEqual(metar.representation.value, "point")
        self.assertEqual(metar.guidance_scale, 1.0)
        self.assertTrue(metar.options["historical_fallback_enabled"])
        self.assertIn("mesonet.agron.iastate.edu", metar.options["historical_endpoint"])
        self.assertTrue(acars.enabled)
        self.assertEqual(acars.source_type, "madis_acars")
        self.assertEqual(acars.options["dataset_path"], "point/acars/netcdf")
        for source in (
            config.get_source("madis_radiosonde"),
            acars,
            profiler,
            nexrad_vwp,
            goes_winds,
        ):
            self.assertNotIn("pressure_levels_hpa", source.options)
        self.assertIsInstance(profiler.options["model_level_heights_msl_m"], dict)
        self.assertIsInstance(nexrad_vwp.options["model_level_heights_msl_m"], dict)

    def test_configuration_round_trip(self) -> None:
        config = ObservationPipelineConfig.load_json(DEFAULT_OBSERVATION_CONFIG)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observations.json"
            config.save_json(path)
            restored = ObservationPipelineConfig.load_json(path)
        self.assertEqual(restored, config)

    def test_guidance_scale_defaults_to_one(self) -> None:
        source = ObservationSourceConfig.from_dict(
            {
                "source_id": "test",
                "source_type": "test",
                "representation": "point",
            }
        )
        self.assertEqual(source.guidance_scale, 1.0)

    def test_variance_scale_is_serialized_and_must_be_positive(self) -> None:
        base = {
            "source_id": "test",
            "source_type": "test",
            "representation": "point",
        }
        source = ObservationSourceConfig.from_dict(
            {**base, "variance_scale": 0.25}
        )
        self.assertEqual(source.variance_scale, 0.25)
        self.assertEqual(source.to_dict()["variance_scale"], 0.25)
        for invalid_scale in (0.0, -0.1, float("inf"), float("nan")):
            with self.subTest(variance_scale=invalid_scale):
                with self.assertRaisesRegex(ValueError, "variance_scale"):
                    ObservationSourceConfig.from_dict(
                        {**base, "variance_scale": invalid_scale}
                    )

    def test_guidance_scale_must_be_non_negative_and_finite(self) -> None:
        base = {
            "source_id": "test",
            "source_type": "test",
            "representation": "point",
        }
        for invalid_scale in (-0.1, float("inf"), float("nan")):
            with self.subTest(guidance_scale=invalid_scale):
                with self.assertRaisesRegex(ValueError, "guidance_scale"):
                    ObservationSourceConfig.from_dict(
                        {**base, "guidance_scale": invalid_scale}
                    )

    def test_availability_cutoff_supports_delayed_and_legacy_modes(self) -> None:
        analysis = datetime(2024, 5, 6, 23, tzinfo=timezone.utc)
        self.assertEqual(
            availability_cutoff(
                analysis,
                {"availability_cutoff_minutes_after_analysis": 30},
            ),
            datetime(2024, 5, 6, 23, 30, tzinfo=timezone.utc),
        )
        self.assertEqual(
            availability_cutoff(
                analysis,
                {"availability_cutoff_minutes_before_analysis": 10},
            ),
            datetime(2024, 5, 6, 22, 50, tzinfo=timezone.utc),
        )
        with self.assertRaisesRegex(ValueError, "only one"):
            availability_cutoff(
                analysis,
                {
                    "availability_cutoff_minutes_after_analysis": 30,
                    "availability_cutoff_minutes_before_analysis": 0,
                },
            )


class GoesSourceTest(unittest.TestCase):
    def test_scan_start_and_operational_satellite(self) -> None:
        path = (
            "noaa-goes16/ABI-L2-MCMIPC/2021/082/00/"
            "OR_ABI-L2-MCMIPC-M6_G16_s20210820001173_e.nc"
        )
        self.assertEqual(
            scan_start_from_path(path),
            datetime(2021, 3, 23, 0, 1, 17),
        )
        self.assertEqual(operational_satellite(datetime(2024, 1, 1), "east"), 16)
        self.assertEqual(operational_satellite(datetime(2025, 4, 7), "east"), 19)
        self.assertEqual(operational_satellite(datetime(2022, 1, 1), "west"), 17)
        self.assertEqual(operational_satellite(datetime(2024, 1, 1), "west"), 18)

    def test_nearest_scan_respects_asymmetric_window(self) -> None:
        class FakeFileSystem:
            @staticmethod
            def ls(prefix: str):
                if prefix.endswith("/00/"):
                    return [
                        "noaa-goes16/ABI-L2-MCMIPC/2024/001/00/"
                        "OR_ABI-L2-MCMIPC-M6_G16_s20240010050000_e.nc",
                        "noaa-goes16/ABI-L2-MCMIPC/2024/001/00/"
                        "OR_ABI-L2-MCMIPC-M6_G16_s20240010057000_e.nc",
                    ]
                if prefix.endswith("/01/"):
                    return [
                        "noaa-goes16/ABI-L2-MCMIPC/2024/001/01/"
                        "OR_ABI-L2-MCMIPC-M6_G16_s20240010103000_e.nc"
                    ]
                raise FileNotFoundError(prefix)

        path, scan_time = find_nearest_scan(
            FakeFileSystem(),
            datetime(2024, 1, 1, 1, 0),
            product="ABI-L2-MCMIPC",
            satellite=16,
            before_minutes=10,
            after_minutes=5,
        )
        self.assertIn("s20240010057000", path)
        self.assertEqual(scan_time, datetime(2024, 1, 1, 0, 57))

    def test_nearest_scan_rejects_products_published_after_cutoff(self) -> None:
        early = (
            "noaa-goes16/ABI-L2-MCMIPC/2024/001/00/"
            "OR_ABI-L2-MCMIPC-M6_G16_s20240010057000_e.nc"
        )
        late = (
            "noaa-goes16/ABI-L2-MCMIPC/2024/001/01/"
            "OR_ABI-L2-MCMIPC-M6_G16_s20240010103000_e.nc"
        )

        class FakeFileSystem:
            @staticmethod
            def ls(prefix: str):
                if prefix.endswith("/00/"):
                    return [early]
                if prefix.endswith("/01/"):
                    return [late]
                raise FileNotFoundError(prefix)

            @staticmethod
            def info(path: str):
                return {
                    "LastModified": (
                        datetime(2024, 1, 1, 1, 20)
                        if path == late
                        else datetime(2024, 1, 1, 0, 59)
                    )
                }

        path, scan_time = find_nearest_scan(
            FakeFileSystem(),
            datetime(2024, 1, 1, 1, 0),
            product="ABI-L2-MCMIPC",
            satellite=16,
            before_minutes=10,
            after_minutes=5,
            publication_cutoff=datetime(2024, 1, 1, 1, 10),
            require_publication_time=True,
        )
        self.assertEqual(path, early)
        self.assertEqual(scan_time, datetime(2024, 1, 1, 0, 57))

    def test_geostationary_lat_lon_at_nadir(self) -> None:
        latitude, longitude = geostationary_lat_lon(
            np.asarray([0.0]),
            np.asarray([0.0]),
            {
                "perspective_point_height": 35_786_023.0,
                "semi_major_axis": 6_378_137.0,
                "semi_minor_axis": 6_356_752.31414,
                "longitude_of_projection_origin": -75.0,
            },
        )
        np.testing.assert_allclose(latitude, [[0.0]], atol=1e-5)
        np.testing.assert_allclose(longitude, [[-75.0]], atol=1e-5)

    def test_longitude_convention_matches_target_grid(self) -> None:
        source = np.asarray([[-100.0, -75.0]], dtype=np.float32)
        longitude_360 = match_longitude_convention(
            source,
            np.asarray([[225.0, 300.0]], dtype=np.float32),
        )
        longitude_180 = match_longitude_convention(
            longitude_360,
            np.asarray([[-135.0, -60.0]], dtype=np.float32),
        )
        np.testing.assert_allclose(longitude_360, [[260.0, 285.0]])
        np.testing.assert_allclose(longitude_180, source)

    def test_masked_regridding_preserves_valid_values(self) -> None:
        values = np.asarray([[2.0, 99.0], [4.0, 6.0]], dtype=np.float32)
        valid = np.asarray([[True, False], [True, True]])

        def identity_regridder(data):
            return data

        regridded, target_valid = regrid_masked(
            values,
            valid,
            identity_regridder,
            minimum_coverage=0.5,
        )
        np.testing.assert_array_equal(target_valid, valid)
        np.testing.assert_allclose(regridded[valid], values[valid])
        self.assertTrue(np.isnan(regridded[~valid]).all())


class MrmsSourceTest(unittest.TestCase):
    def test_timestamp_parsing(self) -> None:
        path = (
            "noaa-mrms-pds/CONUS/MergedReflectivityQCComposite_00.50/"
            "20240506/MRMS_MergedReflectivityQCComposite_00.50_"
            "20240506-225800.grib2.gz"
        )
        self.assertEqual(
            mrms_time_from_path(path),
            datetime(2024, 5, 6, 22, 58),
        )

    def test_reflectivity_classification_preserves_valid_no_echo(self) -> None:
        raw = np.asarray([[20.0, -99.0, -999.0, np.nan]], dtype=np.float32)
        values, valid, echo = classify_reflectivity(
            raw, clear_air_floor_dbz=-10.0
        )
        np.testing.assert_array_equal(valid, [[True, True, False, False]])
        np.testing.assert_array_equal(echo, [[True, False, False, False]])
        self.assertEqual(values[0, 0], 20.0)
        self.assertEqual(values[0, 1], -10.0)
        self.assertTrue(np.isnan(values[0, 2]))

    def test_discovery_rejects_objects_published_after_cutoff(self) -> None:
        class FakeFileSystem:
            paths = [
                "noaa-mrms-pds/CONUS/MergedReflectivityQCComposite_00.50/"
                "20240506/MRMS_MergedReflectivityQCComposite_00.50_"
                "20240506-225600.grib2.gz",
                "noaa-mrms-pds/CONUS/MergedReflectivityQCComposite_00.50/"
                "20240506/MRMS_MergedReflectivityQCComposite_00.50_"
                "20240506-225800.grib2.gz",
            ]

            def ls(self, prefix: str):
                if prefix.endswith("/20240506/"):
                    return self.paths
                raise FileNotFoundError(prefix)

            def info(self, path: str):
                if "225800" in path:
                    return {"LastModified": datetime(2024, 5, 6, 23, 0, 30)}
                return {"LastModified": datetime(2024, 5, 6, 22, 57)}

        path, observation_time, publication_time = find_nearest_product(
            FakeFileSystem(),
            datetime(2024, 5, 6, 23, 0),
            product="MergedReflectivityQCComposite_00.50",
            before_minutes=15,
            after_minutes=0,
            availability_cutoff=datetime(2024, 5, 6, 23, 0),
        )
        self.assertIn("225600", path)
        self.assertEqual(observation_time, datetime(2024, 5, 6, 22, 56))
        self.assertEqual(publication_time, datetime(2024, 5, 6, 22, 57))


class MrmsQpeSourceTest(unittest.TestCase):
    def test_qpe_classification_preserves_valid_zero(self) -> None:
        raw = np.asarray([[0.0, 2.5, -1.0, -999.0, np.nan]], dtype=np.float32)
        values, valid = classify_qpe(raw)
        np.testing.assert_array_equal(
            valid, [[True, True, False, False, False]]
        )
        np.testing.assert_allclose(values[0, :2], [0.0, 2.5])
        self.assertTrue(np.isnan(values[0, 2:]).all())

    def test_qpe_classification_applies_sanity_maximum(self) -> None:
        values, valid = classify_qpe(
            np.asarray([[499.0, 501.0]], dtype=np.float32),
            maximum_precipitation_mm=500.0,
        )
        np.testing.assert_array_equal(valid, [[True, False]])
        self.assertEqual(values[0, 0], 499.0)
        self.assertTrue(np.isnan(values[0, 1]))

    def test_preparation_applies_apcp_log_transform_and_mask(self) -> None:
        analysis_time = datetime(2024, 5, 6, 23, tzinfo=timezone.utc)
        config = ObservationPipelineConfig.load_json(
            DEFAULT_OBSERVATION_CONFIG
        ).get_source("mrms_qpe")
        latitudes = np.asarray([[35.0, 35.0], [36.0, 36.0]], dtype=np.float32)
        longitudes = np.asarray(
            [[-100.0, -99.0], [-100.0, -99.0]], dtype=np.float32
        )
        raw_qpe = np.asarray([[0.0, 1.0], [3.0, -1.0]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            raw_path = directory / (
                "MRMS_RadarOnly_QPE_01H_00.00_20240506-230000.grib2.gz"
            )
            raw_path.touch()
            grid_path = directory / "grid.npz"
            np.savez(grid_path, lats=latitudes, lons=longitudes)
            normalization_path = directory / "normalization.nc"
            xr.Dataset(
                {"APCP": (("statistic",), np.asarray([0.0, 1.0]))}
            ).to_netcdf(normalization_path)
            output_path = directory / "mrms_qpe_obs.npz"
            asset = MrmsQpeAsset(
                path=raw_path,
                object_key=raw_path.name,
                observation_time=datetime(2024, 5, 6, 23),
            )

            with patch(
                "observations.sources.mrms_qpe._read_grib",
                return_value=(raw_qpe, latitudes, longitudes),
            ), patch(
                "observations.sources.mrms_qpe.make_xesmf_regridder",
                return_value=lambda data: data,
            ):
                observations = prepare_mrms_qpe_observations(
                    asset=asset,
                    analysis_time=analysis_time,
                    hrrr_grid_path=grid_path,
                    normalization_path=normalization_path,
                    output_path=output_path,
                    config=config,
                )

        np.testing.assert_array_equal(
            observations.valid_mask[0, ..., 0],
            [[True, True], [True, False]],
        )
        np.testing.assert_allclose(
            observations.values[0, ..., 0][observations.valid_mask[0, ..., 0]],
            np.log1p([0.0, 1.0, 3.0]),
        )
        self.assertEqual(observations.metadata.attributes["variable"], "APCP")
        self.assertEqual(observations.metadata.attributes["transform"], "log1p")
        self.assertIsNone(observations.variances)


class MadisRadiosondeSourceTest(unittest.TestCase):
    def _config(
        self,
        *,
        before_minutes: int = 120,
        variables: tuple[str, ...] = ("TMP",),
    ) -> ObservationSourceConfig:
        return ObservationSourceConfig.from_dict(
            {
                "source_id": "madis_radiosonde",
                "source_type": "madis_raob",
                "representation": "point",
                "enabled": True,
                "required": False,
                "variance_scale": 0.1,
                "assimilation_window": {
                    "before_minutes": before_minutes,
                    "after_minutes": 0,
                },
                "options": {
                    "variables": list(variables),
                    "maximum_interpolation_gap_hpa": 100,
                    "download_attempts": 1,
                    "download_retry_seconds": 0,
                },
            }
        )

    def test_download_decompresses_hourly_netcdf_atomically(self) -> None:
        requested = []

        def fake_get(url, timeout, user_agent, username, password):
            requested.append(url)
            return gzip.compress(b"CDF\x01synthetic")

        with tempfile.TemporaryDirectory() as directory:
            asset = download_madis_radiosondes(
                datetime(2024, 5, 6, 23, tzinfo=timezone.utc),
                directory,
                self._config(before_minutes=0),
                http_get=fake_get,
                now=lambda: datetime(2024, 5, 7, tzinfo=timezone.utc),
            )
            self.assertEqual(asset.path.read_bytes(), b"CDF\x01synthetic")
            self.assertEqual(len(asset.paths), 1)
            self.assertTrue(requested[0].endswith("/20240506_2300.gz"))
            self.assertFalse(asset.path.with_suffix(".nc.part").exists())

    def test_missing_local_cache_is_reported_as_unavailability(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                MadisRadiosondeAvailabilityError,
                "No cached MADIS radiosonde files",
            ):
                find_local_madis_radiosondes(
                    directory,
                    datetime(2024, 5, 6, 23, tzinfo=timezone.utc),
                    self._config(before_minutes=0),
                )

    def test_prepare_maps_qc_passing_temperature_to_model_channel(self) -> None:
        analysis_time = datetime(2024, 5, 6, 23, tzinfo=timezone.utc)
        epoch = analysis_time.timestamp()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            raw_path = directory / "madis_raob_20240506T230000Z.nc"
            profile_shape = (1, 3)
            dataset = xr.Dataset(
                {
                    "staName": (("recNum",), np.asarray([b"KDEN"])),
                    "staLat": (("recNum",), np.asarray([39.5], dtype=np.float32)),
                    "staLon": (("recNum",), np.asarray([-100.5], dtype=np.float32)),
                    "synTime": (("recNum",), np.asarray([epoch], dtype=np.float64)),
                    "prMan": (("recNum", "manLevel"), np.asarray([[1000.0, 900.0, 800.0]], dtype=np.float32)),
                    "tpMan": (("recNum", "manLevel"), np.asarray([[290.0, 280.0, 270.0]], dtype=np.float32)),
                    "tpManDD": (("recNum", "manLevel"), np.asarray([[b"S", b"S", b"X"]], dtype="S1")),
                }
            )
            dataset.to_netcdf(raw_path)
            grid_path = directory / "grid.npz"
            lats = np.asarray([[39.0, 39.0], [40.0, 40.0]], dtype=np.float32)
            lons = np.asarray([[-101.0, -100.0], [-101.0, -100.0]], dtype=np.float32)
            np.savez(grid_path, lats=lats, lons=lons)
            normalization_path = directory / "normalization.nc"
            stats = np.vstack(
                [
                    np.full(20, 280.0),
                    np.full(20, 2.0),
                    np.full(20, 200.0),
                    np.full(20, 330.0),
                ]
            ).astype(np.float32)
            xr.Dataset({"TMP": (("stat", "level"), stats)}).to_netcdf(normalization_path)
            output_path = directory / "raob_obs.npz"
            asset = MadisRadiosondeAsset(
                paths=(raw_path,),
                request_urls=("https://example.test/raob.gz",),
                retrieved_at=analysis_time,
            )

            observations = prepare_madis_radiosonde_observations(
                asset,
                analysis_time,
                grid_path,
                normalization_path,
                output_path,
                self._config(),
            )

            channel_900 = 3 * 20 + MODEL_PRESSURE_LEVELS.index(900)
            channel_1000 = 3 * 20 + MODEL_PRESSURE_LEVELS.index(1000)
            self.assertIn(channel_900, observations.channels)
            self.assertIn(channel_1000, observations.channels)
            np.testing.assert_allclose(observations.values[channel_900], [[0.0]])
            np.testing.assert_allclose(observations.values[channel_1000], [[5.0]])
            self.assertIsNone(observations.variances)
            self.assertTrue(output_path.is_file())
            self.assertNotIn(3 * 20 + MODEL_PRESSURE_LEVELS.index(800), observations.channels)

    def test_prepare_converts_dewpoint_depression_to_model_spfh(self) -> None:
        analysis_time = datetime(2024, 5, 6, 23, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            raw_path = directory / "madis_raob_20240506T230000Z.nc"
            dataset = xr.Dataset(
                {
                    "staName": (("recNum",), np.asarray([b"KDEN"])),
                    "staLat": (("recNum",), np.asarray([39.5], dtype=np.float32)),
                    "staLon": (("recNum",), np.asarray([-100.5], dtype=np.float32)),
                    "synTime": (("recNum",), np.asarray([analysis_time.timestamp()])),
                    "prMan": (
                        ("recNum", "manLevel"),
                        np.asarray([[1000.0, 900.0, 800.0]], dtype=np.float32),
                        {"units": "hectopascal"},
                    ),
                    "tpMan": (
                        ("recNum", "manLevel"),
                        np.asarray([[290.0, 285.0, 275.0]], dtype=np.float32),
                        {"units": "kelvin"},
                    ),
                    "tpManDD": (
                        ("recNum", "manLevel"),
                        np.asarray([[b"S", b"S", b"S"]], dtype="S1"),
                    ),
                    "tdMan": (
                        ("recNum", "manLevel"),
                        np.asarray([[0.0, 5.0, 5.0]], dtype=np.float32),
                        {"units": "kelvin", "long_name": "Dew Point Depression - Mandatory level"},
                    ),
                    "tdManDD": (
                        ("recNum", "manLevel"),
                        np.asarray([[b"S", b"S", b"X"]], dtype="S1"),
                    ),
                }
            )
            dataset.to_netcdf(raw_path)

            grid_path = directory / "grid.npz"
            np.savez(
                grid_path,
                lats=np.asarray([[39.0, 39.0], [40.0, 40.0]], dtype=np.float32),
                lons=np.asarray([[-101.0, -100.0], [-101.0, -100.0]], dtype=np.float32),
            )
            normalization_path = directory / "normalization.nc"
            stats = np.vstack(
                [np.zeros(20), np.ones(20), np.zeros(20), np.full(20, 0.05)]
            ).astype(np.float32)
            xr.Dataset({"SPFH": (("stat", "level"), stats)}).to_netcdf(
                normalization_path
            )

            observations = prepare_madis_radiosonde_observations(
                MadisRadiosondeAsset(
                    paths=(raw_path,),
                    request_urls=("https://example.test/raob.gz",),
                    retrieved_at=analysis_time,
                ),
                analysis_time,
                grid_path,
                normalization_path,
                directory / "raob_obs.npz",
                self._config(variables=("SPFH",)),
            )

            channel_900 = 5 * 20 + MODEL_PRESSURE_LEVELS.index(900)
            channel_1000 = 5 * 20 + MODEL_PRESSURE_LEVELS.index(1000)
            expected_900 = 0.622 * 9.911891 / (900.0 - 0.378 * 9.911891)
            expected_1000 = 0.622 * 19.179969 / (1000.0 - 0.378 * 19.179969)
            np.testing.assert_allclose(observations.values[channel_900], [[expected_900]], rtol=1e-5)
            np.testing.assert_allclose(observations.values[channel_1000], [[expected_1000]], rtol=1e-5)
            self.assertIsNone(observations.variances)
            self.assertEqual(
                observations.metadata.attributes["physical_units"]["SPFH"],
                "kg kg-1",
            )
            self.assertEqual(
                observations.metadata.attributes["moisture_conversion"],
                "tdMan dewpoint depression subtracted from tpMan",
            )
            self.assertNotIn(5 * 20 + MODEL_PRESSURE_LEVELS.index(800), observations.channels)


class MetarSourceTest(unittest.TestCase):
    def test_visibility_excludes_reporting_ceiling_and_higher_values(self) -> None:
        self.assertAlmostEqual(_visibility_meters(9.0), 9.0 * 1609.344)
        self.assertIsNone(_visibility_meters(10.0))
        self.assertIsNone(_visibility_meters("10+"))
        self.assertIsNone(_visibility_meters(15.0))

    def test_cloud_categories_preserve_ceiling_and_censor_automated_clear(self) -> None:
        automated_clear = _physical_values(
            {"elev": 100.0, "clouds": [{"cover": "CLR"}]}
        )
        self.assertNotIn("TCDC", automated_clear)
        self.assertNotIn("HGTCC", automated_clear)

        manual_clear = _physical_values(
            {"elev": 100.0, "clouds": [{"cover": "SKC"}]}
        )
        self.assertEqual(manual_clear["TCDC"], 0.0)
        self.assertNotIn("HGTCC", manual_clear)

        layered = _physical_values(
            {
                "elev": 100.0,
                "clouds": [
                    {"cover": "SCT", "base": 1000},
                    {"cover": "BKN", "base": 3000},
                    {"cover": "OVC", "base": 8000},
                ],
            }
        )
        self.assertEqual(layered["TCDC"], 100.0)
        geometric_height_m = 100.0 + 3000.0 * 0.3048
        expected_ceiling = (
            6_356_766.0
            * geometric_height_m
            / (6_356_766.0 + geometric_height_m)
        )
        self.assertAlmostEqual(layered["HGTCC"], expected_ceiling)

    @staticmethod
    def config(*, after_minutes: int = 0, **options) -> ObservationSourceConfig:
        merged_options = {
            "variables": ["T2M", "D2M", "UGRD10M", "VGRD10M", "MSLMA", "VIS"],
            "require_receipt_time": True,
            "surface_level": 20.0,
            "download_attempts": 1,
            "download_retry_seconds": 0.0,
        }
        merged_options.update(options)
        return ObservationSourceConfig(
            source_id="metar",
            source_type="awc_metar",
            representation=ObservationKind.POINT,
            enabled=True,
            variance_scale=0.1,
            assimilation_window=AssimilationWindowConfig(
                before_minutes=75,
                after_minutes=after_minutes,
            ),
            options=merged_options,
        )

    @staticmethod
    def report(
        station: str,
        observation_time: datetime,
        receipt_time: datetime,
        **values,
    ) -> dict:
        return {
            "icaoId": station,
            "obsTime": int(observation_time.timestamp()),
            "receiptTime": receipt_time.isoformat().replace("+00:00", "Z"),
            "lat": 40.0,
            "lon": -100.0,
            **values,
        }

    def test_causal_selection_uses_nearest_report_per_station(self) -> None:
        analysis = datetime(2024, 5, 6, 23, tzinfo=timezone.utc)
        reports = [
            self.report(
                "KAAA",
                datetime(2024, 5, 6, 22, 55, tzinfo=timezone.utc),
                datetime(2024, 5, 6, 22, 56, tzinfo=timezone.utc),
                temp=10.0,
            ),
            self.report(
                "KAAA",
                datetime(2024, 5, 6, 23, 25, tzinfo=timezone.utc),
                datetime(2024, 5, 6, 23, 26, tzinfo=timezone.utc),
                temp=11.0,
            ),
            self.report(
                "KBBB",
                datetime(2024, 5, 6, 22, 57, tzinfo=timezone.utc),
                datetime(2024, 5, 6, 23, 31, tzinfo=timezone.utc),
                temp=12.0,
            ),
        ]
        selected = select_metar_reports(
            reports,
            analysis,
            self.config(after_minutes=30),
        )
        self.assertEqual([report["icaoId"] for report in selected], ["KAAA"])
        self.assertEqual(selected[0]["temp"], 10.0)

    def test_nearest_selection_prefers_earlier_observation_on_equal_distance(self) -> None:
        analysis = datetime(2024, 5, 6, 23, tzinfo=timezone.utc)
        reports = [
            self.report(
                "KAAA",
                datetime(2024, 5, 6, 22, 55, tzinfo=timezone.utc),
                datetime(2024, 5, 6, 22, 56, tzinfo=timezone.utc),
                temp=10.0,
            ),
            self.report(
                "KAAA",
                datetime(2024, 5, 6, 23, 5, tzinfo=timezone.utc),
                datetime(2024, 5, 6, 23, 6, tzinfo=timezone.utc),
                temp=11.0,
            ),
        ]
        selected = select_metar_reports(
            reports,
            analysis,
            self.config(after_minutes=30),
        )
        self.assertEqual(selected[0]["temp"], 10.0)

    def test_wind_components_follow_meteorological_convention(self) -> None:
        eastward, northward = wind_components(10.0, 270.0)
        self.assertAlmostEqual(eastward, 5.14444, places=5)
        self.assertAlmostEqual(northward, 0.0, places=5)
        self.assertIsNone(wind_components(10.0, "VRB"))
        self.assertEqual(wind_components(0.0, None), (0.0, 0.0))

    def test_download_writes_provenance_cache(self) -> None:
        analysis = datetime(2024, 5, 6, 23, tzinfo=timezone.utc)
        body = json.dumps(
            [
                self.report(
                    "KAAA",
                    datetime(2024, 5, 6, 22, 55, tzinfo=timezone.utc),
                    datetime(2024, 5, 6, 22, 58, tzinfo=timezone.utc),
                    temp=10.0,
                )
            ]
        ).encode()
        calls = []

        def fake_get(url, timeout, user_agent):
            calls.append((url, timeout, user_agent))
            return body

        with tempfile.TemporaryDirectory() as directory:
            asset = download_metar_reports(
                analysis,
                directory,
                self.config(),
                http_get=fake_get,
                now=lambda: datetime(2024, 5, 6, 23, 5, tzinfo=timezone.utc),
            )
            cached = json.loads(asset.path.read_text(encoding="utf-8"))

        self.assertEqual(len(calls), 1)
        self.assertIn("format=json", calls[0][0])
        self.assertIn("date=2024-05-06T23%3A00%3A00Z", calls[0][0])
        self.assertEqual(cached["schema"], "noaa-awc-metar-cache-v1")
        self.assertEqual(cached["reports"][0]["icaoId"], "KAAA")

    def test_download_rejects_dates_outside_awc_retention_without_retry(self) -> None:
        calls = []

        def unexpected_get(url, timeout, user_agent):
            calls.append(url)
            return b"[]"

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                MetarAvailabilityError,
                "only retains the previous 30 days",
            ):
                download_metar_reports(
                    datetime(2024, 5, 7, tzinfo=timezone.utc),
                    directory,
                    self.config(download_attempts=3),
                    http_get=unexpected_get,
                    now=lambda: datetime(2026, 12, 5, tzinfo=timezone.utc),
                )

        self.assertEqual(calls, [])

    def test_download_reuses_historical_cache_outside_awc_retention(self) -> None:
        analysis = datetime(2024, 5, 7, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "awc_metar_20240507T000000Z.json"
            path.write_text(
                json.dumps(
                    {
                        "schema": "noaa-awc-metar-cache-v1",
                        "request_url": "https://example.test/metar",
                        "retrieved_at": "2024-05-07T00:05:00Z",
                        "reports": [
                            self.report(
                                "KAAA",
                                datetime(2024, 5, 6, 23, 55, tzinfo=timezone.utc),
                                datetime(2024, 5, 6, 23, 58, tzinfo=timezone.utc),
                                temp=10.0,
                            )
                        ],
                    }
                ),
                encoding="utf-8",
            )
            asset = download_metar_reports(
                analysis,
                directory,
                self.config(),
                http_get=lambda *args: self.fail("cache should avoid network access"),
                now=lambda: datetime(2026, 12, 5, tzinfo=timezone.utc),
            )

        self.assertEqual(asset.path, path)

    def test_download_uses_iem_archive_outside_awc_retention(self) -> None:
        analysis = datetime(2024, 5, 7, tzinfo=timezone.utc)
        body = (
            "station,valid,lon,lat,elevation,tmpf,dwpf,drct,sknt,mslp,alti,vsby,"
            "skyc1,skyl1,skyc2,skyl2,skyc3,skyl3,skyc4,skyl4\n"
            "AAA,2024-05-06 23:55,-100.0000,40.0000,300.00,50.00,41.00,270.00,"
            "10.00,1012.3,29.92,7.00,SCT,2000.00,BKN,5000.00,,,,\n"
            "OUT,2024-05-06 23:55,-10.0000,40.0000,50.00,70.00,50.00,180.00,"
            "5.00,1010.0,29.80,10.00,CLR,,,,,,,\n"
        ).encode()
        calls = []

        def fake_get(url, timeout, user_agent):
            calls.append((url, timeout, user_agent))
            return body

        with tempfile.TemporaryDirectory() as directory:
            asset = download_metar_reports(
                analysis,
                directory,
                self.config(
                    historical_fallback_enabled=True,
                    historical_endpoint="https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py",
                ),
                http_get=fake_get,
                now=lambda: datetime(2026, 12, 5, tzinfo=timezone.utc),
            )
            cached = json.loads(asset.path.read_text(encoding="utf-8"))

        self.assertEqual(len(calls), 1)
        self.assertIn("sts=2024-05-06T22%3A45%3A00Z", calls[0][0])
        self.assertIn("ets=2024-05-07T00%3A01%3A00Z", calls[0][0])
        self.assertIn("report_type=3&report_type=4", calls[0][0])
        self.assertIn("data=vsby", calls[0][0])
        self.assertIn("data=alti", calls[0][0])
        self.assertIn("data=skyc1", calls[0][0])
        self.assertIn("elev=yes", calls[0][0])
        self.assertEqual(asset.provider, "Iowa Environmental Mesonet ASOS archive")
        self.assertEqual(cached["schema"], "iem-asos-metar-cache-v1")
        self.assertEqual([report["icaoId"] for report in cached["reports"]], ["AAA"])
        self.assertAlmostEqual(cached["reports"][0]["temp"], 10.0)
        self.assertAlmostEqual(cached["reports"][0]["dewp"], 5.0)
        self.assertEqual(cached["reports"][0]["slp"], 1012.3)
        self.assertEqual(cached["reports"][0]["visib"], 7.0)
        self.assertAlmostEqual(cached["reports"][0]["altim"], 1013.2075, places=4)
        self.assertEqual(cached["reports"][0]["elev"], 300.0)
        self.assertEqual(
            cached["reports"][0]["clouds"],
            [
                {"cover": "SCT", "base": 2000.0},
                {"cover": "BKN", "base": 5000.0},
            ],
        )
        self.assertTrue(cached["reports"][0]["receiptTimeEstimated"])

    def test_prepare_derives_pressure_cloud_cover_and_ceiling(self) -> None:
        analysis = datetime(2024, 5, 6, 23, tzinfo=timezone.utc)
        report = self.report(
            "KAAA",
            datetime(2024, 5, 6, 22, 55, tzinfo=timezone.utc),
            datetime(2024, 5, 6, 22, 58, tzinfo=timezone.utc),
            temp=10.0,
            dewp=5.0,
            altim=1000.0,
            elev=100.0,
            clouds=[
                {"cover": "SCT", "base": 1500},
                {"cover": "BKN", "base": 3000},
                {"cover": "OVC", "base": 8000},
            ],
            lat=39.5,
            lon=-100.5,
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            raw_path = directory / "awc_metar_20240506T230000Z.json"
            raw_path.write_text(
                json.dumps(
                    {
                        "schema": "noaa-awc-metar-cache-v1",
                        "request_url": "https://example.test/metar",
                        "retrieved_at": "2024-05-06T23:05:00Z",
                        "reports": [report],
                    }
                ),
                encoding="utf-8",
            )
            grid_path = directory / "grid.npz"
            np.savez(
                grid_path,
                lats=np.asarray([[39.0, 39.0], [40.0, 40.0]], dtype=np.float32),
                lons=np.asarray([[-101.0, -100.0], [-101.0, -100.0]], dtype=np.float32),
                OROG_raw=np.full((2, 2), 200.0, dtype=np.float32),
            )
            normalization_path = directory / "normalization.nc"
            xr.Dataset(
                {
                    "PRES": ("stat", [0.0, 1.0]),
                    "TCDC": ("stat", [0.0, 1.0]),
                    "HGTCC": ("stat", [0.0, 1.0]),
                }
            ).to_netcdf(normalization_path)
            output_path = directory / "metar_obs.npz"
            observations = prepare_metar_observations(
                MetarAsset(
                    raw_path,
                    "https://example.test/metar",
                    datetime(2024, 5, 6, 23, 5, tzinfo=timezone.utc),
                ),
                analysis,
                grid_path,
                normalization_path,
                output_path,
                self.config(variables=["PRES", "TCDC", "HGTCC"]),
            )

        self.assertEqual(observations.channels, (120, 129, 135))
        self.assertAlmostEqual(float(observations.values[120][0, 0]), 97635.94, places=1)
        self.assertEqual(float(observations.values[129][0, 0]), 100.0)
        self.assertAlmostEqual(float(observations.values[135][0, 0]), 6.922878, places=5)
        pressure_details = observations.metadata.attributes[
            "surface_pressure_details_by_channel"
        ]["120"][0]
        self.assertAlmostEqual(pressure_details["station_pressure_pa"], 98817.12, places=1)
        self.assertEqual(pressure_details["station_elevation_m"], 100.0)
        self.assertEqual(pressure_details["model_elevation_m"], 200.0)
        self.assertEqual(
            observations.metadata.attributes["transforms"], {"HGTCC": "log1p"}
        )

    def test_fractional_hrrr_coordinates(self) -> None:
        grid_lats = np.asarray([[39.0, 39.0], [40.0, 40.0]], dtype=np.float32)
        grid_lons = np.asarray([[-101.0, -100.0], [-101.0, -100.0]], dtype=np.float32)
        coordinates, in_domain = lat_lon_to_hrrr_fractional_coordinates(
            np.asarray([39.5]),
            np.asarray([-100.5]),
            grid_lats,
            grid_lons,
        )
        np.testing.assert_allclose(
            coordinates,
            [[0.5115, 0.4787]],
            atol=1e-3,
        )
        np.testing.assert_array_equal(in_domain, [True])

    def test_prepare_normalizes_and_serializes_point_observations(self) -> None:
        analysis = datetime(2024, 5, 6, 23, tzinfo=timezone.utc)
        report = self.report(
            "KAAA",
            datetime(2024, 5, 6, 22, 55, tzinfo=timezone.utc),
            datetime(2024, 5, 6, 22, 58, tzinfo=timezone.utc),
            temp=10.0,
            dewp=5.0,
            wspd=10,
            wdir=270,
            slp=1012.0,
            visib=5.0,
            altim=999.0,
            lat=39.5,
            lon=-100.5,
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            raw_path = directory / "awc_metar_20240506T230000Z.json"
            raw_path.write_text(
                json.dumps(
                    {
                        "schema": "noaa-awc-metar-cache-v1",
                        "request_url": "https://example.test/metar",
                        "retrieved_at": "2024-05-06T23:05:00Z",
                        "reports": [report],
                    }
                ),
                encoding="utf-8",
            )
            grid_path = directory / "grid.npz"
            np.savez(
                grid_path,
                lats=np.asarray([[39.0, 39.0], [40.0, 40.0]], dtype=np.float32),
                lons=np.asarray([[-101.0, -100.0], [-101.0, -100.0]], dtype=np.float32),
            )
            normalization_path = directory / "normalization.nc"
            xr.Dataset(
                {
                    "T2M": ("stat", [280.0, 2.0]),
                    "D2M": ("stat", [275.0, 2.0]),
                    "UGRD10M": ("stat", [0.0, 5.0]),
                    "VGRD10M": ("stat", [0.0, 5.0]),
                    "MSLMA": ("stat", [100000.0, 1000.0]),
                    "VIS": ("stat", [9.0, 1.0]),
                }
            ).to_netcdf(normalization_path)
            output_path = directory / "metar_obs.npz"
            observations = prepare_metar_observations(
                MetarAsset(
                    raw_path,
                    "https://example.test/metar",
                    datetime(2024, 5, 6, 23, 5, tzinfo=timezone.utc),
                ),
                analysis,
                grid_path,
                normalization_path,
                output_path,
                self.config(),
            )
            restored = PointObservationSet.load_npz(output_path)

        self.assertEqual(observations.channels, (121, 123, 124, 125, 128, 133))
        np.testing.assert_allclose(
            restored.locations[123],
            [[0.5115, 0.4787, 20.0]],
            atol=1e-3,
        )
        self.assertAlmostEqual(float(restored.values[123][0, 0]), 1.575, places=5)
        self.assertAlmostEqual(float(restored.values[121][0, 0]), 1.2, places=5)
        expected_visibility = np.log1p(5.0 * 1609.344) - 9.0
        self.assertAlmostEqual(
            float(restored.values[133][0, 0]), expected_visibility, places=5
        )
        self.assertIsNone(observations.variances)
        self.assertIsNone(restored.variances)
        self.assertEqual(
            restored.metadata.attributes["station_ids_by_channel"]["123"],
            ["KAAA"],
        )
        self.assertEqual(restored.metadata.attributes["transforms"], {"VIS": "log1p"})


if __name__ == "__main__":
    unittest.main()
