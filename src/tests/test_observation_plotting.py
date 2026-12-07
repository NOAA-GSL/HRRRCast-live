"""Tests for prepared-observation overlays on forecast maps."""

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import observations.plotting as observation_plotting
from observations.plotting import (
    ObservationOverlay,
    _NormalizationCache,
    fractional_grid_to_lat_lon,
)
from observations.schema import DenseObservationSet, ObservationMetadata, PointObservationSet


class ObservationPlottingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.analysis_time = datetime(2024, 5, 6, 23, tzinfo=timezone.utc)
        self.latitudes = np.asarray([[30.0, 30.0], [31.0, 31.0]], dtype=np.float32)
        self.longitudes = np.asarray([[-101.0, -100.0], [-101.0, -100.0]], dtype=np.float32)

    def metadata(self, source_id: str, **attributes) -> ObservationMetadata:
        return ObservationMetadata(
            source_id=source_id,
            analysis_time=self.analysis_time,
            observation_time=self.analysis_time,
            grid_id="hrrr-conus",
            normalized=False,
            attributes=attributes,
        )

    def test_fractional_grid_coordinates_are_bilinearly_interpolated(self) -> None:
        locations = np.asarray([[0.5, 0.25, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
        latitudes, longitudes = fractional_grid_to_lat_lon(
            locations, self.latitudes, self.longitudes
        )
        np.testing.assert_allclose(latitudes, [30.5, 31.0])
        np.testing.assert_allclose(longitudes, [-100.75, -100.0])

    def test_point_and_dense_archives_overlay_matching_variables(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            point = PointObservationSet(
                metadata=self.metadata(
                    "metar",
                    variables=["T2M"],
                    channel_indices={"T2M": 123},
                ),
                locations={123: np.asarray([[0.5, 0.5, 20.0]], dtype=np.float32)},
                values={123: np.asarray([[285.0]], dtype=np.float32)},
                variances={123: np.asarray([[1.0]], dtype=np.float32)},
            )
            point.save_npz(directory / "metar_obs.npz")

            dense = DenseObservationSet(
                metadata=self.metadata("mrms", variable="REFC"),
                values=np.asarray(
                    [[[[5.0], [15.0]], [[25.0], [35.0]]]], dtype=np.float32
                ),
                variances=1.0,
                valid_mask=np.ones((1, 2, 2, 1), dtype=bool),
                latitudes=self.latitudes,
                longitudes=self.longitudes,
            )
            dense.save_npz(directory / "mrms_obs.npz")

            overlay = ObservationOverlay.from_directory(directory, self.analysis_time)

            figure, axis = plt.subplots()
            point_count = overlay.add_to_axes(
                axis,
                var_name="T2M",
                level=None,
                grid_latitudes=self.latitudes,
                grid_longitudes=self.longitudes,
                cmap="viridis",
                norm=None,
                vmin=270.0,
                vmax=300.0,
            )
            self.assertEqual(point_count, 1)
            self.assertEqual(len(axis.collections), 1)
            self.assertEqual(axis.get_legend().get_texts()[0].get_text(), "metar obs (n=1)")
            plt.close(figure)

            figure, axis = plt.subplots()
            dense_count = overlay.add_to_axes(
                axis,
                var_name="REFC",
                level=None,
                grid_latitudes=self.latitudes,
                grid_longitudes=self.longitudes,
                cmap="viridis",
                norm=None,
                vmin=0.0,
                vmax=40.0,
            )
            self.assertEqual(dense_count, 4)
            self.assertGreater(len(axis.collections), 0)
            self.assertEqual(axis.get_legend().get_texts()[0].get_text(), "mrms obs (n=4)")
            plt.close(figure)

    def test_normalized_point_values_are_plotted_in_physical_units(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            normalization_path = directory / "normalization.nc"
            xr.Dataset(
                {"T2M": (("statistic",), np.asarray([280.0, 2.0], dtype=np.float32))}
            ).to_netcdf(normalization_path)
            metadata = ObservationMetadata(
                source_id="metar",
                analysis_time=self.analysis_time,
                observation_time=self.analysis_time,
                grid_id="hrrr-conus",
                normalized=True,
                attributes={"normalization_file": str(normalization_path)},
            )
            PointObservationSet(
                metadata=metadata,
                locations={123: np.asarray([[0.5, 0.5, 20.0]], dtype=np.float32)},
                values={123: np.asarray([[2.5]], dtype=np.float32)},
                variances={123: 1.0},
            ).save_npz(directory / "metar_obs.npz")

            overlay = ObservationOverlay.from_directory(directory, self.analysis_time)
            figure, axis = plt.subplots()
            count = overlay.add_to_axes(
                axis,
                var_name="T2M",
                level=None,
                grid_latitudes=self.latitudes,
                grid_longitudes=self.longitudes,
                cmap="viridis",
                norm=None,
                vmin=270.0,
                vmax=300.0,
            )
            self.assertEqual(count, 1)
            np.testing.assert_allclose(axis.collections[0].get_array(), [285.0])
            plt.close(figure)

    def test_normalized_qpe_is_inverse_transformed_to_millimetres(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            normalization_path = directory / "normalization.nc"
            xr.Dataset(
                {"APCP": (("statistic",), np.asarray([0.5, 2.0], dtype=np.float32))}
            ).to_netcdf(normalization_path)
            metadata = ObservationMetadata(
                source_id="mrms_qpe",
                analysis_time=self.analysis_time,
                observation_time=self.analysis_time,
                grid_id="hrrr-conus",
                normalized=True,
                attributes={
                    "normalization_file": str(normalization_path),
                    "variable": "APCP",
                    "transform": "log1p",
                    "units": "mm",
                },
            )
            physical = _NormalizationCache().physical_values(
                np.asarray([(np.log1p(3.0) - 0.5) / 2.0], dtype=np.float32),
                metadata,
                "APCP",
                None,
            )
        np.testing.assert_allclose(physical, [3.0], rtol=1e-6)

    def test_per_variable_transform_restores_metar_visibility_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            normalization_path = Path(directory_name) / "normalization.nc"
            xr.Dataset(
                {
                    "T2M": (("statistic",), np.asarray([280.0, 2.0], dtype=np.float32)),
                    "VIS": (("statistic",), np.asarray([9.0, 1.0], dtype=np.float32)),
                }
            ).to_netcdf(normalization_path)
            metadata = ObservationMetadata(
                source_id="metar",
                analysis_time=self.analysis_time,
                observation_time=self.analysis_time,
                grid_id="hrrr-conus",
                normalized=True,
                attributes={
                    "normalization_file": str(normalization_path),
                    "transforms": {"VIS": "log1p"},
                },
            )
            cache = _NormalizationCache()
            visibility_metres = cache.physical_values(
                np.asarray([np.log1p(10.0 * 1609.344) - 9.0], dtype=np.float32),
                metadata,
                "VIS",
                None,
            )
            temperature_kelvin = cache.physical_values(
                np.asarray([2.5], dtype=np.float32), metadata, "T2M", None
            )

        np.testing.assert_allclose(visibility_metres, [10.0 * 1609.344], rtol=1e-6)
        np.testing.assert_allclose(temperature_kelvin, [285.0], rtol=1e-6)

    def test_legacy_metar_visibility_processing_metadata_restores_visibility(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            normalization_path = Path(directory_name) / "normalization.nc"
            xr.Dataset(
                {"VIS": (("statistic",), np.asarray([9.0, 1.0], dtype=np.float32))}
            ).to_netcdf(normalization_path)
            metadata = ObservationMetadata(
                source_id="metar",
                analysis_time=self.analysis_time,
                observation_time=self.analysis_time,
                grid_id="hrrr-conus",
                normalized=True,
                attributes={
                    "normalization_file": str(normalization_path),
                    "visibility_processing": (
                        "AWC visib/IEM vsby statute miles converted to metres, then log1p"
                    ),
                },
            )
            physical = _NormalizationCache().physical_values(
                np.asarray([np.log1p(3.0 * 1609.344) - 9.0], dtype=np.float32),
                metadata,
                "VIS",
                None,
            )

        np.testing.assert_allclose(physical, [3.0 * 1609.344], rtol=1e-6)

    def test_normalization_defaults_to_repository_model_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            normalization_path = directory / "normalize-stats.nc"
            xr.Dataset(
                {"T2M": (("statistic",), np.asarray([280.0, 2.0], dtype=np.float32))}
            ).to_netcdf(normalization_path)
            PointObservationSet(
                metadata=ObservationMetadata(
                    source_id="metar",
                    analysis_time=self.analysis_time,
                    observation_time=self.analysis_time,
                    grid_id="hrrr-conus",
                    normalized=True,
                ),
                locations={123: np.asarray([[0.5, 0.5, 20.0]], dtype=np.float32)},
                values={123: np.asarray([[2.5]], dtype=np.float32)},
                variances={123: 1.0},
            ).save_npz(directory / "metar_obs.npz")

            with patch.object(
                observation_plotting, "DEFAULT_NORMALIZATION_FILE", normalization_path
            ):
                overlay = ObservationOverlay.from_directory(directory, self.analysis_time)
                figure, axis = plt.subplots()
                count = overlay.add_to_axes(
                    axis,
                    var_name="T2M",
                    level=None,
                    grid_latitudes=self.latitudes,
                    grid_longitudes=self.longitudes,
                    cmap="viridis",
                    norm=None,
                    vmin=270.0,
                    vmax=300.0,
                )
            self.assertEqual(count, 1)
            np.testing.assert_allclose(axis.collections[0].get_array(), [285.0])
            plt.close(figure)

    def test_archives_for_other_analysis_times_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            metadata = ObservationMetadata(
                source_id="metar",
                analysis_time=datetime(2024, 5, 7, 0, tzinfo=timezone.utc),
                observation_time=datetime(2024, 5, 7, 0, tzinfo=timezone.utc),
                grid_id="hrrr-conus",
                normalized=False,
            )
            PointObservationSet(
                metadata=metadata,
                locations={123: np.asarray([[0.0, 0.0, 20.0]], dtype=np.float32)},
                values={123: np.asarray([[285.0]], dtype=np.float32)},
                variances={123: 1.0},
            ).save_npz(directory / "metar_obs.npz")

            overlay = ObservationOverlay.from_directory(directory, self.analysis_time)
            self.assertEqual(overlay.observations, ())


if __name__ == "__main__":
    unittest.main()
