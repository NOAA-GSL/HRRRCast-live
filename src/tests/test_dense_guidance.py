"""Focused tests for dense clean-state SDA guidance."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from score_based_da import (
    DenseGuidance,
    PointDiagnosticSlice,
    PointGuidance,
    compute_channel_guidance_scales,
    compute_dense_observation_gradient,
    compute_effective_point_counts,
    compute_point_guidance_scales,
    compute_sda_posterior_guidance,
)


class DenseObservationGradientTest(unittest.TestCase):
    def test_point_guidance_scales_inverse_observation_density(self) -> None:
        operator = lambda state: state
        adjoint = lambda residual: residual
        density = [tf.constant([[1.0, 2.0]], dtype=tf.float32)]

        with patch(
            "score_based_da.compute_observation_density_factors",
            return_value=density,
        ):
            scales = compute_point_guidance_scales(
                operator,
                adjoint,
                base_scale=2.0,
            )

        np.testing.assert_allclose(scales[0].numpy(), [[2.0, 1.0]])

    def test_channel_guidance_uses_effective_point_counts(self) -> None:
        operator = lambda state: state
        operator.metadata = SimpleNamespace(
            selected_variables=np.asarray([0, 2], dtype=np.int32)
        )
        scales = [
            tf.constant([[1.0, 0.5]], dtype=tf.float32),
            tf.constant([[2.0]], dtype=tf.float32),
        ]

        effective_counts, reference_count = compute_effective_point_counts(
            operator,
            scales,
            num_state_channels=4,
        )
        channel_scales = compute_channel_guidance_scales(
            effective_counts,
            reference_count,
            minimum_scale=1.0,
            maximum_scale=100.0,
        )

        self.assertAlmostEqual(reference_count, 1.75)
        expected = np.asarray(
            [
                1.0 + 99.0 * (1.0 - 1.5 / 1.75),
                100.0,
                1.0,
                100.0,
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(channel_scales.numpy(), expected, rtol=1e-6)

    def test_channel_guidance_clamps_median_and_higher_counts_to_minimum(self) -> None:
        channel_scales = compute_channel_guidance_scales(
            [0.0, 5.0, 10.0, 20.0],
            reference_count=10.0,
            minimum_scale=1.0,
            maximum_scale=100.0,
        )

        np.testing.assert_allclose(
            channel_scales.numpy(),
            [100.0, 50.5, 1.0, 1.0],
        )

    def test_channel_guidance_without_points_uses_maximum_scale(self) -> None:
        effective_counts, reference_count = compute_effective_point_counts(
            None,
            1.0,
            num_state_channels=3,
        )
        channel_scales = compute_channel_guidance_scales(
            effective_counts,
            reference_count,
        )

        self.assertEqual(reference_count, 1.0)
        np.testing.assert_allclose(
            channel_scales.numpy(),
            [0.125, 0.125, 0.125],
        )

    def test_masked_cells_ignore_nan_values_and_variances(self) -> None:
        prediction = tf.zeros((1, 1, 2, 1), dtype=tf.float32)
        target = tf.constant([[[[2.0], [np.nan]]]], dtype=tf.float32)
        variance = tf.constant([[[[0.5], [np.nan]]]], dtype=tf.float32)
        mask = tf.constant([[[[True], [False]]]])

        gradient = compute_dense_observation_gradient(
            prediction=prediction,
            target=target,
            t=tf.constant(0, dtype=tf.int32),
            valid_mask=mask,
            observation_variance=variance,
            diffusion_gamma=0.0,
            guidance_scale=0.5,
        )

        np.testing.assert_allclose(
            gradient.numpy(),
            np.asarray([[[[2.0], [0.0]]]], dtype=np.float32),
        )

    def test_mrms_guidance_only_updates_selected_state_channel(self) -> None:
        x_t = tf.zeros((1, 1, 2, 4), dtype=tf.float32)
        target = tf.constant([[[[3.0], [5.0]]]], dtype=tf.float32)
        mask = tf.constant([[[[True], [False]]]])

        _, guidance_score = compute_sda_posterior_guidance(
            x_t=x_t,
            denoise_fn=lambda state: state,
            t=tf.constant(0, dtype=tf.int32),
            dense_guidance=[
                DenseGuidance(
                    target=target,
                    channel_indices=(2,),
                    variance=1.0,
                    gamma=0.0,
                    guidance_scale=1.0,
                    mask=mask,
                )
            ],
        )

        expected = np.zeros((1, 1, 2, 4), dtype=np.float32)
        expected[0, 0, 0, 2] = 3.0
        np.testing.assert_allclose(guidance_score.numpy(), expected)

    def test_overlapping_dense_terms_are_added(self) -> None:
        x_t = tf.zeros((1, 1, 1, 2), dtype=tf.float32)

        _, guidance_score = compute_sda_posterior_guidance(
            x_t=x_t,
            denoise_fn=lambda state: state,
            t=tf.constant(0, dtype=tf.int32),
            dense_guidance=[
                DenseGuidance(
                    target=tf.constant([[[[2.0]]]], dtype=tf.float32),
                    channel_indices=(0,),
                    variance=1.0,
                    gamma=0.0,
                ),
                DenseGuidance(
                    target=tf.constant([[[[3.0]]]], dtype=tf.float32),
                    channel_indices=(0,),
                    variance=1.0,
                    gamma=0.0,
                ),
            ],
        )

        np.testing.assert_allclose(
            guidance_score.numpy(),
            np.asarray([[[[5.0, 0.0]]]], dtype=np.float32),
        )

    def test_dense_term_maps_multiple_channels_in_declared_order(self) -> None:
        x_t = tf.zeros((1, 1, 1, 4), dtype=tf.float32)

        _, guidance_score = compute_sda_posterior_guidance(
            x_t=x_t,
            denoise_fn=lambda state: state,
            t=tf.constant(0, dtype=tf.int32),
            dense_guidance=[
                DenseGuidance(
                    target=tf.constant([[[[2.0, 3.0]]]], dtype=tf.float32),
                    channel_indices=(3, 1),
                    variance=1.0,
                    gamma=0.0,
                )
            ],
        )

        np.testing.assert_allclose(
            guidance_score.numpy(),
            np.asarray([[[[0.0, 3.0, 0.0, 2.0]]]], dtype=np.float32),
        )

    def test_point_guidance_is_applied_from_specification(self) -> None:
        x_t = tf.zeros((1, 1, 1, 1), dtype=tf.float32)

        def operator(state: tf.Tensor) -> list[tf.Tensor]:
            return [state[:, 0, 0, :]]

        def adjoint(residual: list[tf.Tensor]) -> tf.Tensor:
            return tf.reshape(residual[0], (1, 1, 1, 1))

        operator.selected_vars = np.asarray([0], dtype=np.int32)
        _, guidance_score = compute_sda_posterior_guidance(
            x_t=x_t,
            denoise_fn=lambda state: state,
            t=tf.constant(0, dtype=tf.int32),
            point_guidance=PointGuidance(
                observations=[tf.constant([[4.0]], dtype=tf.float32)],
                operator=operator,
                adjoint=adjoint,
                variance=2.0,
                gamma=0.0,
                guidance_scale=0.5,
            ),
        )

        np.testing.assert_allclose(
            guidance_score.numpy(),
            np.asarray([[[[1.0]]]], dtype=np.float32),
        )

    def test_progress_metrics_report_fit_and_background_separately(self) -> None:
        x_t = tf.zeros((1, 1, 1, 2), dtype=tf.float32)

        def operator(state: tf.Tensor) -> list[tf.Tensor]:
            return [state[:, 0, 0, :1]]

        def adjoint(residual: list[tf.Tensor]) -> tf.Tensor:
            return tf.pad(
                tf.reshape(residual[0], (1, 1, 1, 1)),
                [[0, 0], [0, 0], [0, 0], [0, 1]],
            )

        operator.selected_vars = np.asarray([0], dtype=np.int32)
        _, _, metrics = compute_sda_posterior_guidance(
            x_t=x_t,
            denoise_fn=lambda state: state,
            t=tf.constant(0, dtype=tf.int32),
            point_guidance=PointGuidance(
                observations=[tf.constant([[2.0]], dtype=tf.float32)],
                operator=operator,
                adjoint=adjoint,
                variance=1.0,
                gamma=0.0,
                diagnostic_slices=(
                    PointDiagnosticSlice(
                        source_id="metar",
                        variable_name="T2M",
                        variable_index=0,
                        start=0,
                        stop=1,
                    ),
                ),
            ),
            dense_guidance=[
                DenseGuidance(
                    target=tf.constant([[[[3.0]]]], dtype=tf.float32),
                    channel_indices=(1,),
                    variance=1.0,
                    gamma=0.0,
                    diagnostic_group="background",
                )
            ],
            return_metrics=True,
        )

        self.assertGreater(float(metrics.local_reduction_percent.numpy()), 0.0)
        self.assertGreater(float(metrics.correction_rms.numpy()), 0.0)
        self.assertIsNotNone(metrics.point_rmse)
        self.assertIsNotNone(metrics.observation_rmse)
        self.assertIsNotNone(metrics.background_rmse)
        self.assertTrue(bool(metrics.finite.numpy()))
        breakdown_keys = {
            (item.source_id, item.variable_name, item.diagnostic_group)
            for item in metrics.fit_breakdown
        }
        self.assertIn(("metar", "T2M", "observation"), breakdown_keys)
        self.assertIn(
            ("dense_observation", "all", "background"), breakdown_keys
        )

    def test_progress_metrics_split_named_dense_channels(self) -> None:
        _, _, metrics = compute_sda_posterior_guidance(
            x_t=tf.zeros((1, 1, 2, 2), dtype=tf.float32),
            denoise_fn=lambda state: state,
            t=tf.constant(0, dtype=tf.int32),
            dense_guidance=[
                DenseGuidance(
                    target=tf.ones((1, 1, 2, 2), dtype=tf.float32),
                    channel_indices=(0, 1),
                    variance=1.0,
                    gamma=0.0,
                    source_id="goes_abi",
                    variable_names=("C07", "C08"),
                )
            ],
            return_metrics=True,
        )

        breakdown = {
            item.variable_name: item for item in metrics.fit_breakdown
        }
        self.assertEqual(set(breakdown), {"C07", "C08"})
        self.assertTrue(
            all(item.source_id == "goes_abi" for item in breakdown.values())
        )
        self.assertTrue(
            all(float(item.count.numpy()) == 2.0 for item in breakdown.values())
        )

    def test_dense_guidance_rejects_unknown_diagnostic_group(self) -> None:
        with self.assertRaisesRegex(ValueError, "diagnostic_group"):
            DenseGuidance(
                target=tf.zeros((1, 1, 1, 1), dtype=tf.float32),
                channel_indices=(0,),
                diagnostic_group="unknown",
            )


if __name__ == "__main__":
    unittest.main()
