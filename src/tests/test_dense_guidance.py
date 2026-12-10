"""Focused tests for dense clean-state SDA guidance."""

import unittest

import numpy as np
import tensorflow as tf

from score_based_da import (
    DenseGuidance,
    PointGuidance,
    compute_dense_observation_gradient,
    compute_sda_posterior_guidance,
)


class DenseObservationGradientTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
