#!/usr/bin/env python3
"""
Weather Forecast Runner Script

This script loads preprocessed GRIB data and runs the neural network forecast model.
This stage is GPU-intensive and handles the autoregressive model inference.

Usage:
    python run_forecast.py <model_path> <preprocessed_data> <lead_hours> [--output_dir DIR]
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import numpy as np
import tensorflow as tf
import xarray as xr
import pandas as pd

from nc2grib import Netcdf2Grib

# Import custom modules (assuming they exist)
try:
    import resnet
except ImportError as e:
    logging.warning(f"Could not import custom modules: {e}")

from diffusion_params import (
    NUM_DIFFUSION_STEPS,
    compute_inference_steps,
    compute_epsilon,
    ddpm,
    ddim,
    ddim_heun,
    dpmpp_2m,
)
from transform import (
    inverse_log_transform_array,
    inverse_neg_log_transform_array,
)
from score_based_da import (
    DenseGuidance,
    PointDiagnosticSlice,
    PointGuidance,
    SDAFitBreakdown,
    compute_sda_posterior_guidance,
    build_observation_operator,
    create_pseudo_station_locations,
    merge_real_observation_data,
    merge_real_station_locations,
    compute_channel_guidance_scales,
    compute_effective_point_counts,
    compute_point_guidance_scales,
    log_sda_fit_summary,
)
from observations import (
    DEFAULT_OBSERVATION_CONFIG,
    DenseObservationSet,
    ObservationKind,
    ObservationPipelineConfig,
    PointObservationSet,
)
import utils
from utils import setup_logging
from diagnostics import compute_diagnostics
from cf_attributes import apply_cf_attributes, get_cf_encoding
from tqdm import tqdm

logger = None


def make_noise(
    anchor_noise: tf.Tensor, hour: int, member_seed: int, rho: float = 0.9
) -> tf.Tensor:
    """Generate blended previous-state + hourly innovation noise.
    
    Args:
        anchor_noise: Previous member noise state, shape (1, H, W, C)
        hour: Lead time hour (used for seed)
        member_seed: Member ID (used for seed)
        rho: Blend factor (1.0 = pure anchor, 0.0 = pure innovation)
    
    Returns:
        Tensor same shape as anchor_noise, blended with innovation
    """
    sigma = tf.sqrt(tf.constant(1.0 - rho**2, dtype=tf.float32))
    eps = tf.random.stateless_normal(
        shape=tf.shape(anchor_noise),
        dtype=tf.float32,
        seed=[member_seed, hour],
    )
    return rho * anchor_noise + sigma * eps


class PreprocessedDataLoader:
    """Handles loading and validation of preprocessed data."""
    
    def __init__(self, preprocessed_file: str):
        self.preprocessed_file = preprocessed_file
        self.data = None
        self.metadata = None
        self._load_data()
    
    def _load_data(self):
        """Load preprocessed data from file."""
        if not os.path.exists(self.preprocessed_file):
            raise FileNotFoundError(f"Preprocessed data file not found: {self.preprocessed_file}")
        
        try:
            logger.info(f"Loading preprocessed data from {self.preprocessed_file}")
            self.data = np.load(self.preprocessed_file)
            
            # Extract metadata
            self.metadata = {
                'init_year': str(self.data['init_year']),
                'init_month': str(self.data['init_month']),
                'init_day': str(self.data['init_day']),
                'init_hh': str(self.data['init_hh']),
                'init_datetime': str(self.data['init_datetime']),
                'pl_vars': self.data['pl_vars'].tolist(),
                'sfc_vars': self.data['sfc_vars'].tolist(),
                'levels': self.data['levels'].tolist(),
                'grid_height': int(self.data['grid_height']),
                'grid_width': int(self.data['grid_width']),
                'downsample_factor': int(self.data['downsample_factor']),
                'norm_file': str(self.data['norm_file'])
            }
            
            logger.info("Preprocessed data loaded successfully")
            logger.info(f"Model input shape: {self.data['model_input'].shape}")
            logger.info(f"Initialization time: {self.metadata['init_datetime']}")
            
        except Exception as e:
            logger.error(f"Error loading preprocessed data: {e}")
            raise
    
    def get_model_input(self) -> np.ndarray:
        """Get the model input array."""
        return self.data['model_input']
    
    def get_coordinates(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get latitude and longitude arrays."""
        return self.data['lats'], self.data['lons']
    
    def get_init_datetime(self) -> datetime:
        """Get initialization datetime."""
        return datetime.fromisoformat(self.metadata['init_datetime'])


class ForecastModel:
    """Handles model loading and inference."""

    def __init__(self, use_tf_function: bool = False):
        self.model = None
        self.use_tf_function = use_tf_function
        self._predict_fn = None
        self._predict_signature = None
        self._input_dtype = None

    @staticmethod
    def setup_tf_environment() -> None:
        """ 
        Set up the TensorFlow environment for optimal performance.
        """
        # use only 1 gpu
        num_gpus = 1
        # Improved CPU/GPU device handling
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            logger.info(f"Num GPUs available: {len(gpus)}")
            tf.config.set_visible_devices(gpus[:num_gpus], "GPU")
            visible_gpus = tf.config.get_visible_devices("GPU")
            logger.info(f"Using GPUs: {[gpu.name for gpu in visible_gpus]}")
            for gpu in tf.config.get_visible_devices("GPU"):
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info("GPU memory growth set for all visible GPUs.")
        else:
            tf.config.set_visible_devices([], "GPU")
            logger.warning("No GPUs used, running on CPU only.")

        # set JIT compilation of graphs
        tf.config.optimizer.set_jit(True)
    
    def load_model(self, model_path: str):
        """Load the TensorFlow model.
        
        Args:
            model_path: Path to the model file to load
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        try:
            logger.info(f"Loading model from {model_path}")
            self.model = tf.keras.models.load_model(
                model_path, 
                safe_mode=False, 
                compile=False
            )
            self._input_dtype = tf.float32
            logger.info(
                "Model loaded successfully; inference mode: %s",
                "tf.function" if self.use_tf_function else "eager",
            )
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def unload_model(self):
        """Unload the current model and free memory."""
        if self.model is not None:
            logger.info("Unloading model")
            # The traced function closes over the model, so release it before
            # deleting the public model reference.
            self._predict_fn = None
            self._predict_signature = None
            self._input_dtype = None
            del self.model
            self.model = None
            # Force garbage collection to free GPU memory
            import gc
            gc.collect()
            tf.keras.backend.clear_session()
            logger.info("Model unloaded successfully")
        else:
            logger.warning("No model to unload")
    
    def predict(
        self, input_data: Union[np.ndarray, tf.Tensor]
    ) -> tf.Tensor:
        """Make prediction using the loaded model."""
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        try:
            input_tensor = tf.convert_to_tensor(
                input_data,
                dtype=self._input_dtype,
            )
            if not self.use_tf_function:
                return self.model(input_tensor, training=False)

            input_shape = tuple(input_tensor.shape.as_list())
            if any(dimension is None for dimension in input_shape):
                raise ValueError(
                    "Model prediction requires a fully defined input shape; "
                    f"received {input_shape}."
                )

            input_signature = tf.TensorSpec(
                shape=input_shape,
                dtype=self._input_dtype,
            )
            if self._predict_signature != input_signature:
                loaded_model = self.model

                @tf.function(input_signature=[input_signature])
                def predict_fn(concrete_input: tf.Tensor) -> tf.Tensor:
                    return loaded_model(concrete_input, training=False)

                self._predict_fn = predict_fn
                self._predict_signature = input_signature
                logger.info(
                    "Tracing model inference with signature %s",
                    input_signature,
                )

            return self._predict_fn(input_tensor)
        except Exception as e:
            logger.error(f"Error during model prediction: {e}")
            raise


def _require_variance_scale(source) -> float:
    """Return an enabled source's finite positive assimilation variance scale."""
    if source.variance_scale is None:
        raise ValueError(
            f"Enabled observation source {source.source_id!r} must define variance_scale."
        )
    scale = float(source.variance_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            f"Observation source {source.source_id!r} variance_scale must be "
            "finite and positive."
        )
    return scale


class WeatherForecaster:
    """Handles the forecasting pipeline."""

    def __init__(
        self,
        data_loader_hrrr: PreprocessedDataLoader,
        data_loader_gfs: PreprocessedDataLoader,
        num_members: int,
        members: List[int],
        batch_size: int,
        use_diffusion: bool,
        lead_hours: int,
        predicted_channels: Optional[int] = None,
        gfs_channels: Optional[int] = None,
        static_channels: Optional[int] = None,
        pmm_alpha: float = 0.65,
        diffusion_sampler: str = "dpmpp-2m",
        noise_rho: float = 0.9,
    ):
        self.data_loader_hrrr = data_loader_hrrr
        self.data_loader_gfs = data_loader_gfs
        self.metadata = data_loader_hrrr.metadata
        self.num_members = num_members
        self.members = members
        self.batch_size = batch_size
        self.use_diffusion = use_diffusion
        self.lead_hours = lead_hours
        self.pmm_alpha = pmm_alpha
        self.diffusion_sampler = diffusion_sampler
        self.noise_rho = noise_rho

        self.inference_steps = None

        # log-transform variables list
        self.LOG_TRANSFORM_VARS = [
            "VIS",
            "APCP",
            "HGTCC",
            "CAPE",
        ]
        self.NEG_LOG_TRANSFORM_VARS = [
            "CIN",
        ]

        # Derive dynamic channel counts if not provided
        pl_vars = self.metadata["pl_vars"]
        sfc_vars = self.metadata["sfc_vars"]
        levels = self.metadata["levels"]
        default_predicted = len(pl_vars) * len(levels) + len(sfc_vars)
        self.input_shape = data_loader_hrrr.get_model_input().shape
        hrrr_channels = self.input_shape[-1]
        nlat, nlon = self.input_shape[1], self.input_shape[2] 

        if predicted_channels is None:
            predicted_channels = default_predicted
        if gfs_channels is None:
            gfs_channels = data_loader_gfs.get_model_input().shape[-1]
        if static_channels is None:
            static_channels = max(hrrr_channels - predicted_channels, 0)

        self.predicted_channels = predicted_channels
        self.gfs_channels = gfs_channels
        self.static_channels = static_channels

        # Load normalization file and construct per-channel mean/std vectors consistent with preprocessing
        norm_file = self.metadata["norm_file"]
        try:
            ds_norm = xr.open_dataset(norm_file)
            self._init_channel_stats(ds_norm)
            ds_norm.close()
            logger.info(
                f"Normalization file loaded and channel stats constructed: {norm_file}"
            )
        except Exception as e:
            logger.error(f"Error loading/processing normalization file: {e}")
            raise

        # Forecast-only noise anchors are allocated after data assimilation so
        # they do not consume GPU memory during the SDA denoiser backward pass.
        self.member_anchors: Dict[int, tf.Tensor] = {}

        # Per-member cumulative precipitation accumulation (diagnostic-only).
        # This is not part of the model state; it is maintained separately so we can
        # write an APCP_TOTAL field alongside the hourly APCP output.
        self.apcp_total_state: Dict[int, np.ndarray] = {
            member: np.zeros((nlat, nlon), dtype=np.float32) for member in self.members
        }

    def _initialize_member_anchors(self) -> None:
        """Allocate forecast noise anchors after data assimilation completes."""
        if self.member_anchors:
            return

        nlat, nlon = self.input_shape[1], self.input_shape[2]
        logger.info("Initializing member anchors for %d members", len(self.members))
        for member in self.members:
            if self.use_diffusion:
                anchor = tf.random.stateless_normal(
                    shape=(nlat, nlon, self.predicted_channels),
                    dtype=tf.float32,
                    seed=[member, 0],
                )
                anchor = tf.expand_dims(anchor, axis=0)
            else:
                anchor = tf.random.stateless_uniform(
                    shape=(),
                    minval=0.0,
                    maxval=1.0,
                    dtype=tf.float32,
                    seed=[member, 0],
                )
                anchor = tf.tile(
                    tf.reshape(anchor, (1, 1, 1, 1)),
                    [1, nlat, nlon, 1],
                )
            self.member_anchors[member] = anchor
        logger.info(
            "Member anchors initialized; noise will be generated on-the-fly "
            "during inference"
        )


    def _compute_inference_steps(self, args, is_da: bool) -> None:
        num_inference_steps = (
            args.da_inference_steps if is_da else args.forecast_inference_steps
        )
        self.inference_steps = tf.constant(
            compute_inference_steps(num_inference_steps),
            dtype=tf.int32,
        )
        logging.info(
            "Using %d diffusion inference steps for %s",
            num_inference_steps,
            "data assimilation" if is_da else "forecasting",
        )

    def _state_channel_name(self, channel_index: int) -> str:
        """Return a stable variable/level label for a flattened state channel."""
        levels = list(self.metadata["levels"])
        pressure_variables = list(self.metadata["pl_vars"])
        pressure_channel_count = len(pressure_variables) * len(levels)
        if channel_index < pressure_channel_count:
            variable_index, level_index = divmod(channel_index, len(levels))
            return f"{pressure_variables[variable_index]}@{levels[level_index]}"
        surface_index = channel_index - pressure_channel_count
        surface_variables = list(self.metadata["sfc_vars"])
        if 0 <= surface_index < len(surface_variables):
            return str(surface_variables[surface_index])
        return f"channel_{channel_index}"


    def _init_channel_stats(self, ds_norm: xr.Dataset):
        """Build flattened mean/std vectors matching channel ordering in preprocessing.

        Ordering used in make_ics preprocessing:
          1. Pressure-level vars in the order (UGRD, VGRD, VVEL, TMP, HGT, SPFH) for each level.
          2. Surface vars in the order stored in metadata['sfc_vars'] (no constants).
        Constants (e.g., LAND, OROG) were appended in preprocessing but are not predicted
        by the diffusion / deterministic heads (first 74 channels). We still include them
        at the tail of the vectors if present so slicing remains safe.
        """
        pl_vars = self.metadata['pl_vars']
        sfc_vars = self.metadata['sfc_vars']
        levels = self.metadata['levels']

        fallback_mins_raw, fallback_maxs_raw = self.get_variable_bounds()

        raw_means: List[float] = []
        raw_stds: List[float] = []
        raw_mins: List[float] = []
        raw_maxs: List[float] = []
        channel_idx = 0

        # Pressure-level variables
        for var in pl_vars:
            if var not in ds_norm.variables:
                # Fallback: fill with zeros/ones to avoid crash
                logger.warning(f"Normalization stats missing for pressure var {var}; using mean=0,std=1")
                for _ in levels:
                    raw_means.append(0.0)
                    raw_stds.append(1.0)
                    raw_mins.append(float(fallback_mins_raw[channel_idx]))
                    raw_maxs.append(float(fallback_maxs_raw[channel_idx]))
                    channel_idx += 1
                continue

            stats = ds_norm[var].values  # shape (stat, level)
            # Safeguard shape
            if stats.shape[0] < 2:
                logger.warning(f"Stats for {var} malformed; using zeros/ones")
                for _ in levels:
                    raw_means.append(0.0)
                    raw_stds.append(1.0)
                    raw_mins.append(float(fallback_mins_raw[channel_idx]))
                    raw_maxs.append(float(fallback_maxs_raw[channel_idx]))
                    channel_idx += 1
                continue

            # If level dimension differs, broadcast or truncate
            nlev_stats = stats.shape[1] if stats.ndim > 1 else 1
            for i, lvl in enumerate(levels):
                if i < nlev_stats:
                    stat_mean = float(stats[0, i])
                    stat_std = float(stats[1, i]) if float(stats[1, i]) != 0 else 1.0
                    stat_min = float(stats[2, i]) if stats.shape[0] > 2 and i < nlev_stats else float(fallback_mins_raw[channel_idx])
                    stat_max = float(stats[3, i]) if stats.shape[0] > 3 and i < nlev_stats else float(fallback_maxs_raw[channel_idx])
                    if np.isnan(stat_min):
                        stat_min = float(fallback_mins_raw[channel_idx])
                    if np.isnan(stat_max):
                        stat_max = float(fallback_maxs_raw[channel_idx])
                else:
                    stat_mean = 0.0
                    stat_std = 1.0
                    stat_min = float(fallback_mins_raw[channel_idx])
                    stat_max = float(fallback_maxs_raw[channel_idx])

                raw_means.append(stat_mean)
                raw_stds.append(stat_std)
                raw_mins.append(stat_min)
                raw_maxs.append(stat_max)
                channel_idx += 1

        # Surface variables (single value per variable)
        for var in sfc_vars:
            if var not in ds_norm.variables:
                logger.warning(f"Normalization stats missing for surface var {var}; using mean=0,std=1")
                raw_means.append(0.0)
                raw_stds.append(1.0)
                raw_mins.append(float(fallback_mins_raw[channel_idx]))
                raw_maxs.append(float(fallback_maxs_raw[channel_idx]))
                channel_idx += 1
                continue

            stats = ds_norm[var].values  # expect (stat, ...)
            if stats.shape[0] < 2:
                logger.warning(f"Stats for {var} malformed; using mean=0,std=1")
                raw_means.append(0.0)
                raw_stds.append(1.0)
                raw_mins.append(float(fallback_mins_raw[channel_idx]))
                raw_maxs.append(float(fallback_maxs_raw[channel_idx]))
                channel_idx += 1
                continue

            stat_mean = float(np.nanmean(stats[0]))
            stat_std = float(np.nanmean(stats[1])) if np.nanmean(stats[1]) != 0 else 1.0
            stat_min = float(np.nanmean(stats[2])) if stats.shape[0] > 2 else float(fallback_mins_raw[channel_idx])
            stat_max = float(np.nanmean(stats[3])) if stats.shape[0] > 3 else float(fallback_maxs_raw[channel_idx])
            if np.isnan(stat_min):
                stat_min = float(fallback_mins_raw[channel_idx])
            if np.isnan(stat_max):
                stat_max = float(fallback_maxs_raw[channel_idx])

            raw_means.append(stat_mean)
            raw_stds.append(stat_std)
            raw_mins.append(stat_min)
            raw_maxs.append(stat_max)
            channel_idx += 1

        self.raw_means = np.array(raw_means, dtype=np.float32)
        self.raw_stds = np.array(raw_stds, dtype=np.float32)
        self.raw_mins = np.array(raw_mins, dtype=np.float32)
        self.raw_maxs = np.array(raw_maxs, dtype=np.float32)

        self.channel_means = self.raw_means
        self.channel_stds = self.raw_stds
        self.channel_mins = (self.raw_mins - self.channel_means) / self.channel_stds
        self.channel_maxs = (self.raw_maxs - self.channel_means) / self.channel_stds

    def denormalize(self, output: np.ndarray) -> np.ndarray:
        """Convert model output back to physical units using stored per-channel stats.

        output: shape (1, H, W, C_out) or (H,W,C_out). We slice stats to C_out.
        """
        try:
            if output.ndim == 3:
                output = output[None, ...]
            C_out = output.shape[-1]
            means = self.channel_means[:C_out][None, None, None, :]
            stds = self.channel_stds[:C_out][None, None, None, :]
            return np.squeeze(output * stds + means)
        except Exception as e:
            logger.error(f"Error in denormalization: {e}")
            raise


    def _apply_inverse_transforms(self, ds: xr.Dataset) -> xr.Dataset:
        """Apply inverse transforms to variables stored in log/signed-log space.

        Returns the same dataset instance with values modified in place for the affected
        variables. Safe to call when variables are absent.
        """
        try:
            for var in self.LOG_TRANSFORM_VARS:
                if var in ds.variables:
                    ds[var] = inverse_log_transform_array(ds[var])
            for var in self.NEG_LOG_TRANSFORM_VARS:
                if var in ds.variables:
                    ds[var] = inverse_neg_log_transform_array(ds[var])
        except Exception as e:
            logger.error(f"Failed applying inverse transforms: {e}")
        return ds

    def _decode_apcp_channel(self, output: tf.Tensor, channel_index: int) -> np.ndarray:
        """Decode one APCP model channel to physical accumulation units."""
        normalized = np.asarray(output[0, :, :, channel_index].numpy(), dtype=np.float32)
        transformed = (
            normalized * self.channel_stds[channel_index]
            + self.channel_means[channel_index]
        )
        return np.asarray(
            inverse_log_transform_array(transformed),
            dtype=np.float32,
        )

    def build_single_hour_dataset(
        self,
        init_datetime: datetime,
        hour: int,
        lats: np.ndarray,
        lons: np.ndarray,
        forecast_norm: np.ndarray,
        apcp_total: Optional[np.ndarray] = None,
    ) -> xr.Dataset:
        """Build an xarray.Dataset for a single lead hour from a normalized forecast slice.

        Args:
            init_datetime: initialization datetime
            hour: lead time in hours (int)
            lats, lons: 2D latitude/longitude arrays (Ny, Nx)
            forecast_norm: normalized model output for this hour, shape (1, Ny, Nx, C)

        Returns:
            xr.Dataset with dims (lead_time=1, time=1, [level], latitude, longitude)
        """
        t0 = time.time()

        # Denormalize to physical units
        denorm = self.denormalize(forecast_norm)
        # Ensure shape (time=1, Ny, Nx, C)
        if denorm.ndim == 3:
            denorm = denorm[None, ...]
        lead_times = [hour]
        valid_times = [init_datetime + timedelta(hours=int(t)) for t in lead_times]
        ds_hour = self.create_xarray_dataset(init_datetime, lead_times, lats, lons, denorm)

        # Inject constants if present in preprocessed NPZ (repeat across lead_time length 1)
        for cname in ["LAND", "OROG"]:
            raw_key = f"{cname}_raw"
            if hasattr(self.data_loader_hrrr, "data") and raw_key in self.data_loader_hrrr.data.files and cname not in ds_hour:
                cvals = self.data_loader_hrrr.data[raw_key].astype(np.float32)
                const_4d = np.tile(cvals[None, None, :, :], (len(lead_times), 1, 1, 1))
                ds_hour[cname] = xr.DataArray(
                    const_4d,
                    dims=("lead_time", "time", "latitude", "longitude"),
                    coords={
                        "lead_time": ("lead_time", lead_times),
                        "time": ("time", valid_times),
                        "latitude": (("latitude", "longitude"), lats),
                        "longitude": (("latitude", "longitude"), lons),
                    },
                    name=cname,
                )
                logger.debug(f"Injected constant field {cname} for hour {hour}")

        # Apply inverse transforms to recover physical units
        ds_hour = self._apply_inverse_transforms(ds_hour)

        # compute diagnostics
        ds_hour = compute_diagnostics(ds_hour)

        # Diagnostic-only cumulative precipitation total for each member.
        # This is intentionally separate from the model-predicted APCP field so the
        # archived forecast remains hourly-accumulated while the diagnostic total is
        # cumulative over the whole forecast.
        if apcp_total is not None:
            apcp_total_da = xr.DataArray(
                np.expand_dims(np.expand_dims(apcp_total, axis=0), axis=0),
                dims=("lead_time", "time", "latitude", "longitude"),
                coords={
                    "lead_time": ("lead_time", [hour]),
                    "time": ("time", [init_datetime + timedelta(hours=int(hour))]),
                    "latitude": ds_hour["latitude"],
                    "longitude": ds_hour["longitude"],
                },
                name="APCP_TOTAL",
            )
            ds_hour["APCP_TOTAL"] = apcp_total_da

        # Apply CF-compliant long_name and units to all variables
        ds_hour = apply_cf_attributes(ds_hour, init_datetime=init_datetime)

        build_time = time.time() - t0
        logger.info(f"Build output dataset in {build_time:.3f}s")

        return ds_hour

    def write_single_hour_netcdf(
        self,
        init_datetime: datetime,
        hour: int,
        ds_hour: xr.Dataset,
        output_dir: str,
        member: Union[int, str],
    ) -> None:
        """Write a NetCDF file for a single lead time.

        Returns the output file path.
        """
        t0 = time.time()

        init_year = self.metadata['init_year']
        init_month = self.metadata['init_month']
        init_day = self.metadata['init_day']
        init_hh = self.metadata['init_hh']
        date_str = f"{init_year}{init_month}{init_day}/{init_hh}"
        utils.make_directory(f"{output_dir}/{date_str}")
        outdir = Path(f"{output_dir}/{date_str}")
        outdir.mkdir(parents=True, exist_ok=True)
        mem_str = str(member)
        if mem_str not in {"avg", "spr"}:
            mem_str = f"m{int(member):02d}"
        nc_path = outdir / f"hrrrcast_{mem_str}_f{hour:02d}.nc"

        # Get CF-compliant encoding
        encoding = get_cf_encoding(ds_hour, init_datetime)
        ds_hour.to_netcdf(nc_path, encoding=encoding)

        write_time = time.time() - t0
        logger.info(f"Wrote NetCDF in {write_time:.3f}s : {nc_path}")

    def write_single_hour_grib2(
        self,
        init_datetime: datetime,
        hour: int,
        ds_hour: xr.Dataset,
        output_dir: str,
        member: Union[int, str],
    ) -> None:
        """Write a GRIB2 file for a single lead time using Netcdf2Grib.

        Netcdf2Grib iterates over available time points; with a single-hour dataset,
        it will produce only the requested f{hour:02d} product.
        """
        t0 = time.time()

        init_year = self.metadata['init_year']
        init_month = self.metadata['init_month']
        init_day = self.metadata['init_day']
        init_hh = self.metadata['init_hh']
        date_str = f"{init_year}{init_month}{init_day}/{init_hh}"
        utils.make_directory(f"{output_dir}/{date_str}")
        outdir = Path(f"{output_dir}/{date_str}")
        outdir.mkdir(parents=True, exist_ok=True)
        mem_str = str(member)
        if mem_str not in {"avg", "spr"}:
            mem_str = f"m{int(member):02d}"
        grib2_path = outdir / f"hrrrcast.{mem_str}.t{init_datetime.hour:02d}z.pgrb2.f{hour:02d}"

        converter = Netcdf2Grib()
        # Ensure ds_hour has exactly one lead_time equal to 'hour'
        if 'lead_time' in ds_hour.coords:
            try:
                # If needed, overwrite lead_time coord to match the requested hour
                ds_hour = ds_hour.assign_coords(lead_time=("lead_time", [hour]))
            except Exception:
                pass
        converter.save_grib2(init_datetime, ds_hour, str(grib2_path))

        write_time = time.time() - t0
        logger.info(f"Wrote GRIB2 in {write_time:.3f}s : {grib2_path}")

    def get_variable_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return (mins, maxs) numpy arrays each shaped (output_channels,).
        """
        raw_bounds = {
            "UGRD":    (-120, 120),
            "VGRD":    (-120, 120),
            "VVEL":    (-30, 30),
            "TMP":     (180, 340),
            "HGT":     (-600, 20000),
            "SPFH":    (0, 0.05),
            "PRES":    (50000, 110000),
            "MSLMA":   (50000, 110000),
            "REFC":    (0, 80),
            "T2M":     (180, 340),
            "UGRD10M": (-100, 100),
            "VGRD10M": (-100, 100),
            "UGRD80M": (-100, 100),
            "VGRD80M": (-100, 100),
            "D2M":     (180, 340),
            "TCDC":    (0, 100),
            "LCDC":    (0, 100),
            "MCDC":    (0, 100),
            "HCDC":    (0, 100),
            "VIS":     (0, 100000),
            "APCP":    (0, 500),
            "HGTCC":   (0, 20000),
            "CAPE":    (0, 7000),
            "CIN":     (-2000, 0),
        }
        mins = []
        maxs = []
        num_levels = len(self.metadata['levels'])
        # Merge 3D and 2D targets into a single loop
        for i, var in enumerate(raw_bounds):
            vmin, vmax = raw_bounds[var]
            if var in self.LOG_TRANSFORM_VARS:
                vmin = np.log1p(vmin)
                vmax = np.log1p(vmax)
            elif var in self.NEG_LOG_TRANSFORM_VARS:
                vmin = np.sign(vmin) * np.log1p(abs(vmin))
                vmax = np.sign(vmax) * np.log1p(abs(vmax))
            # Repeat for each pressure level if 3D, else once
            n_levels = num_levels if i < 6 else 1
            for _ in range(n_levels):
                mins.append(vmin)
                maxs.append(vmax)
        return np.array(mins, dtype=np.float32), np.array(maxs, dtype=np.float32)


    @staticmethod
    def compute_time_features(init_times_np, lead_times_np):
        # Ensure inputs are array-like
        if not isinstance(init_times_np, (list, np.ndarray)):
            init_times_np = [init_times_np]
        if lead_times_np is not None and not isinstance(lead_times_np, (list, np.ndarray)):
            lead_times_np = [lead_times_np]
        # compute valid times
        time_coord = pd.to_datetime(init_times_np)
        if lead_times_np is not None:
            time_coord += pd.to_timedelta(lead_times_np, unit='h')
        # compute cyclical features
        hours = pd.DatetimeIndex(time_coord).hour.astype(np.float32)
        doy = pd.DatetimeIndex(time_coord).dayofyear.astype(np.float32)
        # version masks
        v4 = (time_coord >= np.datetime64("2021-03-23T00")).astype(np.float32)
        v3 = ((time_coord >= np.datetime64("2018-07-12T00")) & (time_coord < np.datetime64("2021-03-23T00"))).astype(np.float32)
        gfs_v15 = ((time_coord >= np.datetime64("2019-06-01T00")) & (time_coord < np.datetime64("2021-03-23T00"))).astype(np.float32)
        # Stack features into shape [B, 7]
        features = np.stack([
            np.sin(2 * np.pi * hours / 24.0).astype(np.float32),
            np.cos(2 * np.pi * hours / 24.0).astype(np.float32),
            np.sin(2 * np.pi * doy / 365.0).astype(np.float32),
            np.cos(2 * np.pi * doy / 365.0).astype(np.float32),
            v4.astype(np.float32),
            v3.astype(np.float32),
            gfs_v15.astype(np.float32),
        ], axis=-1)
        return features

    def date_encoding_tensor(self, init_times_np, lead_times_np):
        """Compute cyclical time encodings and HRRR version masks"""

        def get_encoding_tensor(enc):
            enc = tf.cast(enc, dtype=tf.float32)
            batch_size, lat, lon = tf.shape(enc)[0], self.input_shape[1], self.input_shape[2]
            enc = tf.reshape(enc, (batch_size, 1, 1, 7))
            enc = tf.broadcast_to(enc, (batch_size, lat, lon, 7))
            return enc

        enc = self.compute_time_features(init_times_np, lead_times_np)
        enc = get_encoding_tensor(enc)
        return enc

    def _next_member_noise(self, member: int, hour: int) -> tf.Tensor:
        """Advance a member's noise state by one hour and return it."""
        next_noise = make_noise(self.member_anchors[member], hour, member, self.noise_rho)
        self.member_anchors[member] = next_noise
        return next_noise

    def predict(self, model: ForecastModel, X: tf.Tensor, members: Union[int, List[int]], hour: int) -> tf.Tensor:
        """Predict using diffusion or CRPS model.
        
        Args:
            model: ForecastModel to use for predictions
            X: Input tensor, shape (batch_size, H, W, C)
            members: Single member ID (int) for batch_size=1, or list of member IDs for batch_size>1
                    Length must match batch_size of X.
            hour: Lead time hour to retrieve noise for
        
        Returns:
            Predicted tensor of shape (batch_size, H, W, predicted_channels)
        """
        if self.use_diffusion:
            num_output_channels = self.predicted_channels
            start = self.predicted_channels + self.gfs_channels

            # Advance each member's noise state in-order (hour-to-hour correlation)
            Xn_list = [self._next_member_noise(m, hour) for m in members]
            Xn = tf.concat(Xn_list, axis=0)  # (batch_size, H, W, C)

            def build_diffusion_input(
                X_in: tf.Tensor,
                X_noisy: tf.Tensor,
                step_t: tf.Tensor,
            ) -> tf.Tensor:
                step_encoding = tf.fill(
                    tf.concat([tf.shape(X_in)[:-1], [1]], axis=0),
                    tf.cast(step_t / NUM_DIFFUSION_STEPS, X_in.dtype),
                )
                X_out = tf.concat(
                    [
                        X_in[:, :, :, :start],
                        X_noisy,
                        X_in[:, :, :, start + num_output_channels :-2],
                        step_encoding,
                        X_in[:, :, :, -1:],
                    ],
                    axis=-1,
                )
                return X_out

            def predict_x0_and_epsilon(
                X_in: tf.Tensor,
                X_noisy: tf.Tensor,
                step_t: tf.Tensor,
            ) -> tuple[tf.Tensor, tf.Tensor]:
                X_model = build_diffusion_input(X_in, X_noisy, step_t)
                x_0_pred = model.predict(X_model)
                eps = compute_epsilon(X_noisy, x_0_pred, step_t)
                return x_0_pred, eps

            # iterate over diffusion steps
            n_steps = tf.shape(self.inference_steps)[0]
            prev_x0 = None
            prev_h = None
            for t_ in tf.range(n_steps):
                ti = n_steps - 1 - t_

                # compute predicted noise epsilon at this step
                t = tf.gather(self.inference_steps, ti)
                x0_t, epsilon_t = predict_x0_and_epsilon(X, Xn, t)

                # Choose diffusion sampler
                if ti == 0:
                    Xn = x0_t
                else:
                    tm1 = tf.gather(self.inference_steps, ti - 1)
                    if self.diffusion_sampler == "ddim-heun":
                        x_tm1_pred = ddim(Xn, epsilon_t, t, tm1, seed=members, eta=0.0)

                        _, epsilon_tm1 = predict_x0_and_epsilon(X, x_tm1_pred, tm1)

                        Xn = ddim_heun(Xn, epsilon_t, epsilon_tm1, t, tm1, seed=members, eta=0.0)
                    elif self.diffusion_sampler == "dpmpp-2m":
                        Xn, prev_x0, prev_h = dpmpp_2m(Xn, x0_t, t, tm1, prev_x0=prev_x0, prev_h=prev_h)
                    elif self.diffusion_sampler == "ddim":
                        Xn = ddim(Xn, epsilon_t, t, tm1, seed=members, eta=0.0)
                    else:
                        Xn = ddpm(Xn, epsilon_t, t, tm1, seed=members)

            return Xn
        else:
            # CRPS branch also advances per-member noise state in-order
            Xn_list = [self._next_member_noise(m, hour) for m in members]
            Xn = tf.concat(Xn_list, axis=0)  # (batch_size, H, W, C)
            X = tf.concat(
                [
                    X[:, :, :, :-2],
                    Xn,
                    X[:, :, :, -1:]
                ],
                axis=-1,
            )
            y = model.predict(X)
            return y

    def predict_sda(
        self,
        model: ForecastModel,
        X: tf.Tensor,
        point_guidance: PointGuidance | None,
        dense_guidance: list[DenseGuidance],
        member: int = 0,
    ) -> tf.Tensor:
        """
        Perform diffusion-based prediction with data assimilation guidance.
        Args:
            model: Diffusion model used for prediction.
            X: Input tensor including date encoding.
            point_guidance: Optional point observations and operator guidance.
            dense_guidance: Dense targets and their channel mappings and tuning.
            member (int): Ensemble member seed.
        Returns:
            tf.Tensor: Predicted outputs for the batch.
        """
        num_goes_channels = 10
        num_output_channels = self.predicted_channels + num_goes_channels
        nlat, nlon = self.input_shape[1], self.input_shape[2] 
        input_shape = [self.batch_size, nlat, nlon, num_output_channels]

        # Generate initial noise for the member
        Xn = tf.random.normal(input_shape, dtype=tf.float32, seed=member)

        def build_diffusion_input(
            X_in: tf.Tensor,
            X_noisy: tf.Tensor,
            step_t: tf.Tensor,
        ) -> tf.Tensor:
            step_encoding = tf.fill(
                tf.concat([input_shape[:-1], [1]], axis=0),
                tf.cast(step_t / NUM_DIFFUSION_STEPS, tf.float32),
            )
            lead_encoding = tf.zeros_like(step_encoding, dtype=tf.float32)
            X_out = tf.concat(
                [
                    X_noisy,
                    X_in,
                    step_encoding,
                    lead_encoding,
                ],
                axis=-1, 
            )
            return X_out

        def predict_x0_and_epsilon(
            X_in: tf.Tensor,
            X_noisy: tf.Tensor,
            step_t: tf.Tensor,
            *,
            collect_metrics: bool = False,
        ):
            def denoise_fn(noisy_state: tf.Tensor) -> tf.Tensor:
                X_model = build_diffusion_input(
                    X_in, noisy_state, step_t
                )
                return model.predict(X_model)
            # Apply SDA guidance
            guidance_result = compute_sda_posterior_guidance(
                x_t=X_noisy,
                denoise_fn=denoise_fn,
                t=step_t,
                point_guidance=point_guidance,
                dense_guidance=dense_guidance,
                return_metrics=collect_metrics,
            )
            if collect_metrics:
                x_0_pred, _, metrics = guidance_result
            else:
                x_0_pred, _ = guidance_result
                metrics = None

            eps = compute_epsilon(X_noisy, x_0_pred, step_t)
            return x_0_pred, eps, metrics

        # iterate over diffusion steps
        n_steps = tf.shape(self.inference_steps)[0]
        prev_x0 = None
        prev_h = None
        initial_fit = {
            "point": None,
            "observation": None,
            "background": None,
        }
        initial_fit_breakdown: tuple[SDAFitBreakdown, ...] | None = None
        progress_bar = tqdm(
            tf.range(n_steps),
            total=int(n_steps),
            desc="SDA diffusion",
            unit="step",
        )
        for t_ in progress_bar:
            ti = n_steps - 1 - t_

            # compute predicted noise epsilon at this step
            t = tf.gather(self.inference_steps, ti)
            x0_t, epsilon_t, metrics = predict_x0_and_epsilon(
                X, Xn, t, collect_metrics=True
            )
            if initial_fit_breakdown is None:
                initial_fit_breakdown = metrics.fit_breakdown

            # Update progress bar postfix with metrics
            postfix = {
                "local": (
                    f"{float(metrics.local_reduction_percent.numpy()):+.1f}%"
                ),
                "corr": f"{float(metrics.correction_rms.numpy()):.3g}",
                "finite": bool(metrics.finite.numpy()),
            }
            metric_values = {
                "point": (
                    metrics.point_rmse,
                    metrics.unguided_point_rmse,
                ),
                "observation": (
                    metrics.observation_rmse,
                    metrics.unguided_observation_rmse,
                ),
                "background": (
                    metrics.background_rmse,
                    metrics.unguided_background_rmse,
                ),
            }
            for name, (value, unguided_value) in metric_values.items():
                if value is None:
                    continue
                current = float(value.numpy())
                if initial_fit[name] is None:
                    initial_fit[name] = (
                        float(unguided_value.numpy())
                        if unguided_value is not None
                        else current
                    )
                baseline = initial_fit[name]
                ratio = current / baseline if baseline > 0.0 else 0.0
                short_name = {
                    "point": "pt",
                    "observation": "obs",
                    "background": "bkg",
                }[name]
                postfix[short_name] = f"{ratio:.3f}x"
            if (
                metrics.observation_rmse is not None
                and initial_fit["observation"] is not None
                and initial_fit["observation"] > 0.0
            ):
                observation_ratio = (
                    float(metrics.observation_rmse.numpy())
                    / initial_fit["observation"]
                )
                postfix["total"] = f"{100.0 * (1.0 - observation_ratio ** 2):+.1f}%"
            progress_bar.set_postfix(postfix, refresh=False)

            # Choose diffusion sampler
            if ti == 0:
                Xn = x0_t
            else:
                tm1 = tf.gather(self.inference_steps, ti - 1)

                if self.diffusion_sampler == "ddim-heun":
                    x_tm1_pred = ddim(Xn, epsilon_t, t, tm1, seed=member, eta=0.0)
                    _, epsilon_tm1, _ = predict_x0_and_epsilon(
                        X, x_tm1_pred, tm1
                    )

                    Xn = ddim_heun(Xn, epsilon_t, epsilon_tm1, t, tm1, seed=member, eta=0.0)
                elif self.diffusion_sampler == "dpmpp-2m":
                    Xn, prev_x0, prev_h = dpmpp_2m(Xn, x0_t, t, tm1, prev_x0=prev_x0, prev_h=prev_h)
                elif self.diffusion_sampler == "ddim":
                    Xn = ddim(Xn, epsilon_t, t, tm1, seed=member, eta=0.0)
                else:
                    Xn = ddpm(Xn, epsilon_t, t, tm1, seed=member)

        if initial_fit_breakdown is not None:
            log_sda_fit_summary(initial_fit_breakdown, metrics.fit_breakdown)

        return Xn

    def autoregressive_rollout(self, initial_input: np.ndarray, forcing_input: np.ndarray, model: ForecastModel, 
                             target_hour: int,
                             output_dir: Optional[str] = None,
                             init_datetime: Optional[datetime] = None) -> Dict[int, Dict]:
        """Perform greedy autoregressive rollout with overlapped I/O.

        Persist single-hour NetCDF and GRIB2 files for each lead hour, including f00
        representing the initial state. I/O is done in background threads to overlap
        with forecasting.
        
        Uses correlated noise for each lead time: different noise vectors per lead hour
        but with temporal correlation (rho=0.9 by default) to maintain coherence
        across the forecast period.
        """
        logger.info(f"Starting autoregressive rollout for {target_hour} hours")
        
        # Initial input (updated during rollout)
        X = tf.convert_to_tensor(initial_input, dtype=tf.float32)
        
        # Track state_from_hour per member
        state_from_hour = {
            member: tf.identity(X[0:1, :, :, :self.predicted_channels]) for member in self.members
        }

        start_pred_noise = self.predicted_channels + self.gfs_channels

        lats, lons = self.data_loader_hrrr.get_coordinates()

        # Local helpers to build hourly datasets and fan them out to file writers.
        def write_hour_nc(hour: int, ds_hour: xr.Dataset, member: int) -> None:
            """Write NetCDF for a given hour."""
            try:
                self.write_single_hour_netcdf(init_datetime, hour, ds_hour, output_dir, member)
                logger.debug(f"Completed writing NetCDF hour {hour} for member {member}")
            except Exception as e:
                logger.error(f"Failed writing NetCDF hour {hour} for member {member}: {e}")

        def write_hour_grib2(hour: int, ds_hour: xr.Dataset, member: int) -> None:
            """Write GRIB2 for a given hour."""
            try:
                self.write_single_hour_grib2(init_datetime, hour, ds_hour, output_dir, member)
                logger.debug(f"Completed writing GRIB2 hour {hour} for member {member}")
            except Exception as e:
                logger.error(f"Failed writing GRIB2 hour {hour} for member {member}: {e}")

        def build_and_submit_hour_outputs(hour: int, data: np.ndarray, member: int, apcp_total: Optional[np.ndarray] = None) -> None:
            """Build the dataset in a worker, then submit both file writes."""
            try:
                ds_hour = self.build_single_hour_dataset(
                    init_datetime,
                    hour,
                    lats,
                    lons,
                    data,
                    apcp_total=apcp_total,
                )
            except Exception as e:
                logger.error(f"Failed building dataset for hour {hour} member {member}: {e}")
                return

            nc_executor.submit(write_hour_nc, hour, ds_hour, member)
            grib2_executor.submit(write_hour_grib2, hour, ds_hour, member)

        build_executor = ThreadPoolExecutor(max_workers=len(self.members))
        nc_executor = ThreadPoolExecutor(max_workers=1) # Serial: HDF5 not thread safe
        grib2_executor = ThreadPoolExecutor(max_workers=len(self.members)) # Parallel: locked in save_grib2()
        build_futures = []

        # Semaphore to limit pending build tasks and prevent OOM from too many queued forecasts
        max_pending_builds = 8
        build_semaphore = threading.Semaphore(max_pending_builds)
        
        def submit_with_backpressure(hour: int, data_tensor: tf.Tensor, member: int, apcp_total: Optional[np.ndarray] = None) -> None:
            """Submit build task with semaphore-based backpressure control.
            The tensor->numpy copy happens AFTER semaphore acquisition to prevent
            memory buildup when the queue is full.
            """
            build_semaphore.acquire()  # Block if queue is full
            data = data_tensor.numpy()  # Copy from GPU to CPU only after semaphore acquired
            future = build_executor.submit(build_and_submit_hour_outputs, hour, data, member, apcp_total)
            future.add_done_callback(lambda _: build_semaphore.release())  # Release when done
            build_futures.append(future)

        # Write out hour 0 (f00) products representing the initial state for each member
        for member in self.members:
            submit_with_backpressure(0, state_from_hour[member], member)

        # phase shift of GFS forcing input
        num_members = self.num_members
        members_sorted = list(range(num_members))
        half_count = (num_members // 2 - ((num_members + 1) % 2)) # Half count for symmetry
        step = 1.0 / half_count if half_count > 0 else 0.0
        seq = []
        seq.append(0.0)  # Always include zero phase shift for the first member
        if num_members % 2 == 0:
            seq.append(0.0)
        for i in range(half_count):
            seq.append(step * (i + 1))  # Positive phase shifts
            seq.append(-step * (i + 1))  # Negative phase shifts
        phase_angle = {member: seq[i] for i, member in enumerate(members_sorted)}

        # rollout hour
        rollout_hour = 6

        # Process all hourly steps
        for hour in range(1, target_hour + 1):
            from_hour = ((hour - 1) // rollout_hour) * rollout_hour
            step = hour - from_hour
            logger.info(f"Forecasting hour {hour:2d}: from hour {from_hour:2d} using step {step}h")

            # date encoding
            date_encoding = self.date_encoding_tensor(init_datetime, hour)
            lead_encoding = tf.fill(
                tf.concat([tf.shape(X)[:-1], [1]], axis=0),
                tf.cast(step / 6.0, tf.float32),
            )

            # NOTE: forcing_input no longer includes hour 0, so hour=1 corresponds to index 0
            X_base = tf.concat(
                [
                    X[:, :, :, start_pred_noise:-(7 + 2)],
                    date_encoding,
                    X[:, :, :, -2:-1],
                    lead_encoding,
                ],
                axis=-1,
            )

            # Process members in batches
            batch_size = self.batch_size
            for batch_start in range(0, len(self.members), batch_size):
                batch_end = min(batch_start + batch_size, len(self.members))
                batch_members_list = self.members[batch_start:batch_end]
                
                # Collect inputs for this batch of members
                batch_X_members = []
                
                for member in batch_members_list:
                    # apply phase shift to forcing input index for this member
                    phase_width = from_hour // 12
                    phase_shift = round(phase_width * phase_angle[member])
                    forcing_idx = hour - 1 + phase_shift
                    forcing_idx = np.clip(forcing_idx, 0, forcing_input.shape[0] - 1)

                    # Assemble input for this member
                    X_member = tf.concat(
                        [
                            state_from_hour[member],
                            forcing_input[forcing_idx:forcing_idx + 1, :, :, :],
                            X_base,
                        ],
                        axis=-1,
                    )
                    batch_X_members.append(X_member)
                
                # Stack batch inputs
                X_batch = tf.concat(batch_X_members, axis=0)
                
                # Predict next-hour fields for entire batch using hour-specific noise
                t0 = time.time()
                y_batch = self.predict(model, X_batch, batch_members_list, hour=hour)
                predict_time = time.time() - t0
                logger.info(f"Hour {hour}, batch {batch_start//batch_size + 1}: predict took {predict_time:.3f}s")
                
                y_batch = tf.clip_by_value(
                    y_batch,
                    self.channel_mins[:y_batch.shape[-1]],
                    self.channel_maxs[:y_batch.shape[-1]]
                )
                
                # Process outputs for each member in batch
                for batch_idx, member in enumerate(batch_members_list):
                    y = y_batch[batch_idx:batch_idx+1]

                    apcp_var_index = None
                    if "APCP" in self.metadata["sfc_vars"]:
                        pl_count = len(self.metadata["pl_vars"]) * len(self.metadata["levels"])
                        apcp_var_index = pl_count + self.metadata["sfc_vars"].index("APCP")
                    apcp_total = None
                    if apcp_var_index is not None:
                        apcp_hour = self._decode_apcp_channel(y, apcp_var_index)
                        apcp_total = self.apcp_total_state[member] + apcp_hour
                        self.apcp_total_state[member] = apcp_total

                    # When we reach a 6-hour boundary, update the reference 
                    # state for this member
                    if hour % rollout_hour == 0:
                        state_from_hour[member] = y

                    # Store the output for this hour and member, then submit write task
                    submit_with_backpressure(hour, y, member, apcp_total)

        # Wait for all background work to complete. Build tasks must drain first so
        # they cannot submit into executors that are already shutting down.
        logger.info(f"Waiting for {len(build_futures)} background build operations to complete...")
        for future in as_completed(build_futures):
            try:
                future.result()
            except Exception as e:
                logger.error(f"Background build operation failed: {e}")
        build_executor.shutdown(wait=True)
        nc_executor.shutdown(wait=True)
        grib2_executor.shutdown(wait=True)
        logger.info("All background output operations completed")

        logger.info("Autoregressive rollout completed")

    def create_xarray_dataset(self, init_datetime: datetime, lead_times: List[int],
                            lats: np.ndarray, lons: np.ndarray, data: np.ndarray) -> xr.Dataset:
        """Convert numpy array to xarray.Dataset.
        
        Args:
            init_datetime: Forecast initialization time
            lead_times: List of lead times in hours (e.g., [0, 1, 2] for f00, f01, f02)
            lats, lons: 2D latitude/longitude arrays (Ny, Nx)
            data: Forecast data with shape (n_times, Ny, Nx, C)
        
        Returns:
            xr.Dataset with CF-1.6 compliant forecast structure with separate time
            and lead_time dimensions for flexibility in multi-hour output files.
        """
        data_vars = {}
        var_index = 0

        pl_vars = self.metadata['pl_vars']
        sfc_vars = self.metadata['sfc_vars']
        # Cast pressure levels to int32 (CF-1.6 disallows int64 for coordinates).
        levels = np.asarray(self.metadata['levels'], dtype=np.int32)

        # Compute valid times for all forecast steps
        valid_times = [init_datetime + timedelta(hours=int(t)) for t in lead_times]

        # Pressure-level variables: (lead_time, time, level, latitude, longitude)
        # CF conventions: non-standard dimensions (lead_time) come before T, Z, Y, X
        for pl_var in pl_vars:
            pl_data = np.transpose(data[..., var_index:var_index+len(levels)], (0, 3, 1, 2))
            # Add lead_time dimension at axis 0 (leftmost position)
            pl_data = np.expand_dims(pl_data, axis=0)
            data_vars[pl_var] = xr.DataArray(
                pl_data,
                dims=("lead_time", "time", "level", "latitude", "longitude"),
                coords={
                    "lead_time": ("lead_time", lead_times),
                    "time": ("time", valid_times),
                    "level": ("level", levels),
                    "latitude": (("latitude", "longitude"), lats),
                    "longitude": (("latitude", "longitude"), lons),
                },
                name=pl_var
            )
            var_index += len(levels)

        # Surface variables: (lead_time, time, latitude, longitude)
        # CF conventions: non-standard dimensions (lead_time) come before T, Y, X
        for sfc_var in sfc_vars:
            sfc_data = data[..., var_index]
            # Add lead_time dimension at axis 0 (leftmost position)
            sfc_data = np.expand_dims(sfc_data, axis=0)
            data_vars[sfc_var] = xr.DataArray(
                sfc_data,
                dims=("lead_time", "time", "latitude", "longitude"),
                coords={
                    "lead_time": ("lead_time", lead_times),
                    "time": ("time", valid_times),
                    "latitude": (("latitude", "longitude"), lats),
                    "longitude": (("latitude", "longitude"), lons),
                },
                name=sfc_var
            )
            var_index += 1

        ds = xr.Dataset(data_vars)

        # CF-1.6 §4.4.1: scalar forecast_reference_time (model initialization time).
        ds = ds.assign_coords(
            forecast_reference_time=xr.DataArray(
                np.datetime64(init_datetime, "ns"),
            ),
        )

        return ds
    
    def run_forecast(self, model: ForecastModel, lead_hours: int, model_input: np.ndarray, args, output_dir: str = "./"):
        """Run forecasts"""
        try:
            init_datetime = self.data_loader_hrrr.get_init_datetime()

            self._initialize_member_anchors()

            logger.info(f"Running forecast for {init_datetime} with {lead_hours} hour lead time")
            logger.info(f"Model input shape: {model_input.shape}")
            logger.info(self.metadata)

            # Run autoregressive forecast and write per-hour outputs to disk
            self._compute_inference_steps(args, is_da=False)
            self.autoregressive_rollout(
                model_input,
                self.data_loader_gfs.get_model_input(),
                model,
                lead_hours,
                output_dir=output_dir,
                init_datetime=init_datetime,
            )
            logger.info("Forecast completed successfully (per-hour outputs written during rollout)")
        except Exception as e:
            logger.error(f"Forecast failed: {e}")
            raise

    def _load_goes_guidance(
        self,
        model_input: np.ndarray,
        base_dir: str,
        date_str: str,
        observation_config: ObservationPipelineConfig,
    ) -> tuple[tf.Tensor | None, tf.Tensor, tf.Tensor | float]:
        """Load and validate prepared GOES guidance for one analysis time."""
        num_goes_channels = 10
        nlat, nlon = self.input_shape[1], self.input_shape[2]
        goes_config = observation_config.get_source("goes_abi")
        goes_variance = 1.0
        goes_mask = tf.zeros_like(model_input[..., :1], dtype=tf.float32)

        if not goes_config.enabled:
            return None, goes_mask, goes_variance
        goes_variance = _require_variance_scale(goes_config)

        goes_path = os.path.join(base_dir, date_str, "goes_abi_obs.npz")
        if not os.path.exists(goes_path):
            if goes_config.required:
                raise FileNotFoundError(
                    f"Required prepared GOES observations not found: {goes_path}"
                )
            logger.warning(
                "Prepared GOES observations not found at %s; continuing "
                "without dense GOES guidance.",
                goes_path,
            )
            return None, goes_mask, goes_variance

        goes_observations = DenseObservationSet.load_npz(goes_path)
        expected_bands = list(range(7, 17))
        if not goes_observations.metadata.normalized:
            raise ValueError(
                "Prepared GOES values must be in normalized model space."
            )
        if goes_observations.metadata.attributes.get("bands") != expected_bands:
            raise ValueError(
                "Prepared GOES channels must be ordered as ABI bands 7-16."
            )

        expected_goes_shape = (
            model_input.shape[0],
            nlat,
            nlon,
            num_goes_channels,
        )
        if goes_observations.values.shape != expected_goes_shape:
            raise ValueError(
                f"Prepared GOES values have shape {goes_observations.values.shape}; "
                f"expected {expected_goes_shape}."
            )

        raw_x_g = tf.convert_to_tensor(
            goes_observations.values, dtype=tf.float32
        )
        goes_valid_mask = tf.convert_to_tensor(
            goes_observations.valid_mask, dtype=tf.bool
        )
        x_goes = tf.where(goes_valid_mask, raw_x_g, tf.zeros_like(raw_x_g))
        goes_mask = tf.cast(goes_valid_mask, tf.float32)
        logger.info(
            "Loaded GOES guidance from %s using scan %s.",
            goes_path,
            goes_observations.metadata.observation_time,
        )
        return x_goes, goes_mask, goes_variance

    def _load_dense_state_guidance(
        self,
        model_input: np.ndarray,
        base_dir: str,
        date_str: str,
        observation_config: ObservationPipelineConfig,
        *,
        source_id: str,
        source_type: str,
        variable: str,
    ) -> tuple[
        tf.Tensor | None,
        tf.Tensor,
        tf.Tensor | float,
        int | None,
    ]:
        """Load one dense source that targets an existing surface-state channel."""
        mrms_mask = tf.zeros_like(model_input[..., :1], dtype=tf.bool)
        mrms_variance: tf.Tensor | float = 0.1
        try:
            mrms_config = observation_config.get_source(source_id)
        except KeyError:
            return None, mrms_mask, mrms_variance, None
        if not mrms_config.enabled:
            return None, mrms_mask, mrms_variance, None
        mrms_variance = _require_variance_scale(mrms_config)
        if (
            mrms_config.source_type != source_type
            or mrms_config.representation is not ObservationKind.DENSE
        ):
            raise ValueError(
                f"The {source_id} source must use source_type={source_type!r} "
                "and the dense representation."
            )

        mrms_path = os.path.join(base_dir, date_str, f"{source_id}_obs.npz")
        if not os.path.exists(mrms_path):
            if mrms_config.required:
                raise FileNotFoundError(
                    f"Required prepared {source_id} observations not found: {mrms_path}"
                )
            logger.warning(
                "Prepared %s observations not found at %s; continuing "
                "without dense guidance.",
                source_id,
                mrms_path,
            )
            return None, mrms_mask, mrms_variance, None

        observations = DenseObservationSet.load_npz(mrms_path)
        if not observations.metadata.normalized:
            raise ValueError(
                f"Prepared {source_id} values must be in normalized model space."
            )
        if observations.metadata.attributes.get("variable") != variable:
            raise ValueError(
                f"Prepared {source_id} must contain the normalized {variable} field."
            )
        nlat, nlon = self.input_shape[1], self.input_shape[2]
        if observations.values.ndim != 4 or observations.values.shape[1:] != (
            nlat,
            nlon,
            1,
        ):
            raise ValueError(
                f"Prepared {source_id} values have shape {observations.values.shape}; "
                f"expected (batch, {nlat}, {nlon}, 1)."
            )

        model_batch = int(model_input.shape[0])
        values = observations.values
        if values.shape[0] == 1 and model_batch > 1:
            values = np.broadcast_to(values, (model_batch, *values.shape[1:]))
        elif values.shape[0] != model_batch:
            raise ValueError(
                f"Prepared {source_id} batch size {values.shape[0]} does not match "
                f"model batch size {model_batch}."
            )
        sfc_vars = list(self.metadata["sfc_vars"])
        if variable not in sfc_vars:
            raise ValueError(
                f"The forecast model does not contain an {variable} surface channel."
            )
        level_count = len(self.metadata["levels"])
        variable_index = (
            len(self.metadata["pl_vars"]) * level_count
            + sfc_vars.index(variable)
        )
        valid_mask = np.broadcast_to(observations.valid_mask, values.shape)
        valid_mask = valid_mask & np.isfinite(values)
        valid_count = int(np.count_nonzero(valid_mask))
        if valid_count == 0:
            logger.warning(
                "Prepared %s archive contains no valid observations.", source_id
            )
            return None, mrms_mask, mrms_variance, None

        if observations.variances is None:
            broadcast_variances = np.full(
                values.shape, mrms_variance, dtype=np.float32
            )
        else:
            broadcast_variances = (
                np.broadcast_to(observations.variances, values.shape)
                * np.float32(mrms_variance)
            ).astype(np.float32)
        valid_variances = broadcast_variances[valid_mask]
        if not np.all(np.isfinite(valid_variances)) or np.any(valid_variances <= 0.0):
            raise ValueError(
                f"Prepared {source_id} variances must be finite and positive at valid cells."
            )
        values = np.clip(
            values,
            self.channel_mins[variable_index],
            self.channel_maxs[variable_index],
        ).astype(np.float32)
        logger.info(
            "Loaded %d valid dense %s %s cells from %s (observation time %s).",
            valid_count,
            source_id,
            variable,
            mrms_path,
            observations.metadata.observation_time,
        )
        return (
            tf.convert_to_tensor(values, dtype=tf.float32),
            tf.convert_to_tensor(valid_mask, dtype=tf.bool),
            tf.convert_to_tensor(broadcast_variances, dtype=tf.float32),
            variable_index,
        )

    def _load_mrms_guidance(
        self,
        model_input: np.ndarray,
        base_dir: str,
        date_str: str,
        observation_config: ObservationPipelineConfig,
    ) -> tuple[tf.Tensor | None, tf.Tensor, tf.Tensor | float, int | None]:
        """Load dense reflectivity guidance for the existing REFC channel."""
        return self._load_dense_state_guidance(
            model_input,
            base_dir,
            date_str,
            observation_config,
            source_id="mrms",
            source_type="mrms",
            variable="REFC",
        )

    def _load_mrms_qpe_guidance(
        self,
        model_input: np.ndarray,
        base_dir: str,
        date_str: str,
        observation_config: ObservationPipelineConfig,
    ) -> tuple[tf.Tensor | None, tf.Tensor, tf.Tensor | float, int | None]:
        """Load dense one-hour QPE guidance for the existing APCP channel."""
        return self._load_dense_state_guidance(
            model_input,
            base_dir,
            date_str,
            observation_config,
            source_id="mrms_qpe",
            source_type="mrms_qpe",
            variable="APCP",
        )

    def run_data_assimilation(self, model: ForecastModel, model_input: np.ndarray, args):
        """Run data assimilation."""
        try:
            nlat, nlon = self.input_shape[1], self.input_shape[2]
            init_datetime, init_year, init_month, init_day, init_hh = utils.validate_datetime(args.inittime)
            date_str = f"{init_year}{init_month}{init_day}/{init_hh}"
            observation_config = ObservationPipelineConfig.load_json(
                args.obs_config
            )

            # turn off jit
            tf.config.optimizer.set_jit(False)

            # Construct date encoding tensor
            date_encoding = self.date_encoding_tensor(init_datetime, 0)

            # load dense GOES observations
            num_goes_channels = 10
            x_goes, goes_mask, goes_variance = self._load_goes_guidance(
                model_input=model_input,
                base_dir=args.base_dir,
                date_str=date_str,
                observation_config=observation_config,
            )

            # load dense MRMS observations
            x_mrms, mrms_mask, mrms_variance, mrms_channel_index = self._load_mrms_guidance(
                model_input=model_input,
                base_dir=args.base_dir,
                date_str=date_str,
                observation_config=observation_config,
            )
            x_mrms_qpe, mrms_qpe_mask, mrms_qpe_variance, mrms_qpe_channel_index = self._load_mrms_qpe_guidance(
                model_input=model_input,
                base_dir=args.base_dir,
                date_str=date_str,
                observation_config=observation_config,
            )

            # Downsample static channels and concatenate with date encoding
            start = 2 * self.predicted_channels + self.gfs_channels
            static_tensor = tf.convert_to_tensor(
                model_input[:, :, :, start:start + self.static_channels], dtype=tf.float32)
            X_static = tf.concat([static_tensor, goes_mask, date_encoding], axis=-1)

            # Extract the normalized background forecast state from model_input
            # and downsample it to the SDA grid.
            x_bck = tf.convert_to_tensor(
                model_input[:, :, :, :self.predicted_channels], dtype=tf.float32)

            # clip input to range
            x_bck = tf.clip_by_value(
                x_bck,
                self.channel_mins[:x_bck.shape[-1]],
                self.channel_maxs[:x_bck.shape[-1]]
            )

            # Load every enabled canonical point source. Each archive carries
            # aligned locations and normalized values, with optional genuine
            # per-observation relative variances.
            point_paths = []
            station_location_sets = []
            observation_sets = []
            observation_variance_sets = []
            observation_guidance_scale_sets = []
            point_diagnostic_slices = []
            point_diagnostic_offsets: dict[int, int] = {}
            expected_analysis_time = init_datetime.replace(tzinfo=timezone.utc)
            model_batch = int(model_input.shape[0])
            for source in observation_config.enabled_sources:
                if source.representation is not ObservationKind.POINT:
                    continue
                variance_scale = _require_variance_scale(source)
                point_path = os.path.join(
                    args.base_dir,
                    date_str,
                    f"{source.source_id}_obs.npz",
                )
                if not os.path.exists(point_path):
                    if not source.required:
                        logger.warning(
                            "Skipping optional observation source %s because "
                            "its prepared archive is missing.",
                            source.source_id,
                        )
                        continue
                    raise FileNotFoundError(
                        f"Required point-observation archive is missing for "
                        f"{source.source_id!r}: {point_path}"
                    )

                observations = PointObservationSet.load_npz(point_path)
                if observations.metadata.source_id != source.source_id:
                    raise ValueError(
                        f"Point archive {point_path} declares source_id "
                        f"{observations.metadata.source_id!r}; expected "
                        f"{source.source_id!r}."
                    )
                if observations.metadata.analysis_time != expected_analysis_time:
                    raise ValueError(
                        f"Point archive {point_path} targets analysis time "
                        f"{observations.metadata.analysis_time}; expected "
                        f"{expected_analysis_time}."
                    )
                if not observations.metadata.normalized:
                    raise ValueError(
                        f"Point archive {point_path} must contain normalized values."
                    )
                invalid_channels = [
                    channel
                    for channel in observations.channels
                    if channel >= self.predicted_channels
                ]
                if invalid_channels:
                    raise ValueError(
                        f"Point archive {point_path} contains channels outside "
                        f"the forecast state: {invalid_channels}."
                    )

                station_groups = {
                    str(channel): [
                        tuple(float(value) for value in location)
                        for location in observations.locations[channel]
                    ]
                    for channel in observations.channels
                }
                locations_per_var = {
                    channel: str(channel) for channel in observations.channels
                }
                source_values = {}
                source_variances = {}
                source_guidance_scales = {}
                for channel in observations.channels:
                    values = observations.values[channel]
                    stored_variances = (
                        observations.variances[channel]
                        if observations.variances is not None
                        else None
                    )
                    if values.shape[0] == 1 and model_batch > 1:
                        values = np.broadcast_to(
                            values, (model_batch, values.shape[1])
                        ).copy()
                    elif values.shape[0] != model_batch:
                        raise ValueError(
                            f"Point archive {point_path} has batch size "
                            f"{values.shape[0]}; expected {model_batch}."
                        )
                    if stored_variances is None:
                        variances = np.full(
                            values.shape, variance_scale, dtype=np.float32
                        )
                    else:
                        variances = (
                            np.broadcast_to(stored_variances, values.shape)
                            * np.float32(variance_scale)
                        ).astype(np.float32)
                    source_values[channel] = values
                    source_variances[channel] = variances
                    source_guidance_scales[channel] = np.full(
                        (1, values.shape[1]),
                        source.guidance_scale,
                        dtype=np.float32,
                    )
                    diagnostic_start = point_diagnostic_offsets.get(channel, 0)
                    diagnostic_stop = diagnostic_start + values.shape[1]
                    point_diagnostic_slices.append(
                        PointDiagnosticSlice(
                            source_id=source.source_id,
                            variable_name=self._state_channel_name(channel),
                            variable_index=channel,
                            start=diagnostic_start,
                            stop=diagnostic_stop,
                        )
                    )
                    point_diagnostic_offsets[channel] = diagnostic_stop

                point_paths.append(point_path)
                station_location_sets.append((station_groups, locations_per_var))
                observation_sets.append(source_values)
                observation_variance_sets.append(source_variances)
                observation_guidance_scale_sets.append(source_guidance_scales)
            has_obs = bool(point_paths)

            # Load and merge station locations and observation data, or create pseudo-observations 
            # if no real data is available.
            if has_obs:
                logger.info(
                    "Loading and merging canonical point observations from %s",
                    point_paths,
                )
                station_groups, station_locations_per_var = (
                    merge_real_station_locations(station_location_sets)
                )
                observation_data = merge_real_observation_data(observation_sets)
                observation_variances_per_var = merge_real_observation_data(
                    observation_variance_sets
                )
                observation_guidance_scales_per_var = merge_real_observation_data(
                    observation_guidance_scale_sets
                )

                # clip observations to valid range
                y_obs = []
                for variable_index in sorted(observation_data):
                    values = observation_data[variable_index]
                    if variable_index < self.predicted_channels:
                        values = np.clip(
                            values,
                            self.channel_mins[variable_index],
                            self.channel_maxs[variable_index],
                        )
                    y_obs.append(values)
            else:
                logger.warning(f"No point observations available.")
                if False:
                    logger.warning(f"Using subsampled forecast as pseudo-observations.")
                    station_groups, station_locations_per_var = create_pseudo_station_locations(
                        lat_size=nlat,
                        lon_size=nlon,
                        subsampling_factor=args.subsampling_factor,
                        layout=args.station_layout,
                        operator_type=args.obs_operator,
                        random_seed=args.obs_random_seed,
                        num_variables=self.predicted_channels,
                        level_size=len(self.metadata['levels']) + 1,
                        num_3d_fields=len(self.metadata['pl_vars']),
                        num_2d_fields=len(self.metadata['sfc_vars']),
                    )
                else:
                    logger.warning(f"Using background forecast as guidance.")
                    y_obs, station_groups, station_locations_per_var = None, {}, {}

            # Build observation operator and its adjoint for SDA guidance
            num_sda_channels = self.predicted_channels + num_goes_channels
            H, H_adjoint = build_observation_operator(
                args=args,
                station_groups=station_groups,
                station_locations_per_var=station_locations_per_var,
                lat_size=nlat,
                lon_size=nlon,
                num_variables=num_sda_channels,
                level_size=len(self.metadata['levels']) + 1,
                num_3d_fields=len(self.metadata['pl_vars']),
                num_2d_fields=(
                    len(self.metadata['sfc_vars']) + num_goes_channels
                ),
            )

            # Compute pseudo observations
            if not has_obs and H is not None:
                # The pseudo operator currently selects weather channels only,
                # but H validates the complete joint-state shape.
                pseudo_state = tf.concat(
                    [
                        x_bck,
                        tf.zeros_like(x_bck[..., :num_goes_channels]),
                    ],
                    axis=-1,
                )
                y_obs = H(pseudo_state)
                x_bck = None

            # Use merged, source-specific variances for real observations.
            R_obs = (
                [
                    tf.convert_to_tensor(
                        observation_variances_per_var[variable_index],
                        dtype=tf.float32,
                    )
                    for variable_index in sorted(observation_data)
                ]
                if has_obs
                else 0.1
            )

            # Reduce observation guidance in areas where observation stencils overlap.
            guidance_scale = 1.0
            background_guidance_scale = 0.1

            if H is not None and H_adjoint is not None:
                # Compute guidance scales for each point-observation block based on 
                # the density of observations in the state space. This helps to avoid 
                # over-constraining the analysis in regions with many overlapping observations.
                density_guidance_scale = compute_point_guidance_scales(
                    H,
                    H_adjoint,
                )
                if has_obs:
                    source_guidance_scale = [
                        tf.convert_to_tensor(
                            observation_guidance_scales_per_var[variable_index],
                            dtype=tf.float32,
                        )
                        for variable_index in sorted(observation_data)
                    ]
                    guidance_scale = [
                        density_scale * source_scale
                        for density_scale, source_scale in zip(
                            density_guidance_scale,
                            source_guidance_scale,
                        )
                    ]
                else:
                    guidance_scale = density_guidance_scale

                # Scale each point-observation block according to the effective count
                # for its state channel. Summing only the inverse-density scales keeps
                # configured source weights from changing the estimated observation
                # count.
                effective_observation_counts, reference_observation_count = (
                    compute_effective_point_counts(
                        H,
                        density_guidance_scale,
                        self.predicted_channels,
                    )
                )
                observation_channel_scales = compute_channel_guidance_scales(
                    effective_observation_counts,
                    reference_observation_count,
                    minimum_scale=1.0,
                    maximum_scale=4.0,
                )
                logger.info(
                    "Point guidance uses density-adjusted observation counts with "
                    "reference count %.1f and channel scale range %.3f-%.3f.",
                    reference_observation_count,
                    float(tf.reduce_min(observation_channel_scales).numpy()),
                    float(tf.reduce_max(observation_channel_scales).numpy()),
                )

                selected_variables = tuple(
                    int(value) for value in H.metadata.selected_variables
                )
                guidance_scale = [
                    block_scale * observation_channel_scales[variable_index]
                    for variable_index, block_scale in zip(
                        selected_variables,
                        guidance_scale,
                    )
                ]

                # Increase background guidance for channels with fewer effective
                # point observations. Channels with direct dense observations retain
                # the minimum background scale so the dense source remains primary.
                background_guidance_scale = compute_channel_guidance_scales(
                    effective_observation_counts,
                    reference_observation_count,
                    minimum_scale=0.05,
                    maximum_scale=0.125,
                )
                dense_observed_channels = tuple(
                    channel
                    for channel in (mrms_channel_index, mrms_qpe_channel_index)
                    if channel is not None
                )
                dense_channel_indices = tf.constant(
                    dense_observed_channels,
                    dtype=tf.int32,
                )[:, tf.newaxis]
                background_guidance_scale = tf.tensor_scatter_nd_update(
                    background_guidance_scale,
                    dense_channel_indices,
                    tf.fill([len(dense_observed_channels)], 0.05),
                )


            # Build guidance objects for point and dense sources. The point 
            # guidance uses the merged observation operator and its adjoint, while 
            # the dense guidance uses the loaded dense observations and their masks.
            point_guidance = (
                PointGuidance(
                    observations=y_obs,
                    operator=H,
                    adjoint=H_adjoint,
                    variance=R_obs,
                    gamma=0.01,
                    guidance_scale=guidance_scale,
                    diagnostic_slices=tuple(point_diagnostic_slices),
                )
                if y_obs is not None
                else None
            )

            dense_guidance = []
            if x_bck is not None:
                dense_guidance.append(
                    DenseGuidance(
                        target=x_bck,
                        channel_indices=tuple(range(self.predicted_channels)),
                        variance=0.3,
                        gamma=0.03,
                        guidance_scale=background_guidance_scale,
                        diagnostic_group="background",
                        source_id="background",
                    )
                )
            if x_goes is not None:
                dense_guidance.append(
                    DenseGuidance(
                        target=x_goes,
                        channel_indices=tuple(
                            range(self.predicted_channels, num_sda_channels)
                        ),
                        variance=goes_variance,
                        gamma=0.02,
                        guidance_scale=observation_config.get_source(
                            "goes_abi"
                        ).guidance_scale,
                        mask=goes_mask,
                        source_id="goes_abi",
                        variable_names=tuple(
                            f"C{band:02d}" for band in range(7, 17)
                        ),
                    )
                )
            if x_mrms is not None:
                dense_guidance.append(
                    DenseGuidance(
                        target=x_mrms,
                        channel_indices=(mrms_channel_index,),
                        variance=mrms_variance,
                        gamma=0.02,
                        guidance_scale=observation_config.get_source(
                            "mrms"
                        ).guidance_scale,
                        mask=mrms_mask,
                        source_id="mrms",
                        variable_names=("REFC",),
                    )
                )
            if x_mrms_qpe is not None:
                dense_guidance.append(
                    DenseGuidance(
                        target=x_mrms_qpe,
                        channel_indices=(mrms_qpe_channel_index,),
                        variance=mrms_qpe_variance,
                        gamma=0.02,
                        guidance_scale=observation_config.get_source(
                            "mrms_qpe"
                        ).guidance_scale,
                        mask=mrms_qpe_mask,
                        source_id="mrms_qpe",
                        variable_names=("APCP",),
                    )
                )

            # Call SDA model and then change the model_input to the SDA output
            self._compute_inference_steps(args, is_da=True)

            logger.info("Running data assimilation using SDA model...")
            y_analyses = self.predict_sda(
                model,
                X_static,
                point_guidance=point_guidance,
                dense_guidance=dense_guidance,
                member=self.members[0],
            )
            analysis_state = tf.clip_by_value(
                y_analyses[..., :self.predicted_channels],
                self.channel_mins[:self.predicted_channels],
                self.channel_maxs[:self.predicted_channels],
            )
            logger.info("Data assimilation completed, updating model input with SDA analyses...")
            model_input[:, :, :, :self.predicted_channels] = analysis_state.numpy()

            logger.info("Data assimilation completed successfully")

            # turn jit back on
            tf.config.optimizer.set_jit(True)

        except Exception as e:
            logger.error(f"Data assimilation failed : {e}")
            raise

def run_weather_forecast(forecaster: WeatherForecaster, model: ForecastModel, lead_hours: int, model_input: np.ndarray, args, output_dir: str):
    """Run forecast for a single member. Requires precomputed model_input."""
    try:
        forecaster.run_forecast(model, lead_hours, model_input, args, output_dir)
    except Exception as e:
        logger.error(f"Forecast failed : {e}")
        raise

def run_data_assimilation(forecaster: WeatherForecaster, model: ForecastModel, model_input: np.ndarray, args):
    """Run data assimilation."""
    try:
        forecaster.run_data_assimilation(model, model_input, args)
    except Exception as e:
        logger.error(f"Data assimilation failed : {e}")
        raise


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Weather Forecast Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Arguments for forecast model
    parser.add_argument("model_path", help="Path to the trained model")
    parser.add_argument('inittime', help='Forecast initialization time in format YYYY-MM-DDTHH (e.g., "2024-05-06T23")')
    parser.add_argument("lead_hours", type=int, help="Lead time in hours")
    parser.add_argument("--num_members", type=int, default=1, help="Number of ensemble members to generate")
    parser.add_argument("--members", nargs='+', required=True, help="List of ensemble member IDs (e.g., 0 1 2 or 0,1,2)")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for model inference")
    parser.add_argument("--no_diffusion", default=False, action="store_true", help="Turn off diffusion")
    parser.add_argument("--run_da", default=False, action="store_true",
                        help="Run data assimilation before forecasting")
    parser.add_argument("--sda_model_path", default=None,
                        help="Path to the Score-based DA model; required with --run_da")
    parser.add_argument("--base_dir", default="./", help="Base directory for input preprocessed files")
    parser.add_argument("--output_dir", default="./", help="Output directory for forecast files")
    parser.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    parser.add_argument("--pmm_alpha", type=float, default=0.7,
                        help="Nudge factor toward PMM mean for member outputs (0..1)")
    parser.add_argument("--noise_rho", type=float, default=0.9,
                        help="Noise blend/correlation parameter (0..1)")
    parser.add_argument("--no_nudging", default=False, action="store_true",
                        help="Disable nudging (member perturbation toward consensus)")
    parser.add_argument("--forecast_inference_steps", dest="forecast_inference_steps", required=False, type=int, default=25,
                        help="Number of diffusion inference steps for forecasts (default: 25).")

    # Add arguments for observation operator and station layout
    parser.add_argument("--obs_operator", dest="obs_operator", type=str, choices=["index", "interp", "neighborhood"], default="neighborhood",
                        help="Observation operator type for SDA guidance.")
    parser.add_argument("--station_layout", dest="station_layout", type=str, choices=["uniform", "random"], default="uniform",
                        help="Station layout strategy used to build observation locations.")
    parser.add_argument("--subsampling_factor", dest="subsampling_factor", type=int, default=8,
                        help="Subsampling factor controlling station density.")
    parser.add_argument("--obs_random_seed", dest="obs_random_seed", type=int, default=42,
                        help="Random seed used when station-layout=random.")
    parser.add_argument("--interp_order", dest="interp_order", type=int, default=1,
                        help="Interpolation order for interp operator: 1=bilinear, 2=biquadratic, 3=bicubic.")
    parser.add_argument("--neighborhood_window_size", dest="neighborhood_window_size", type=int, default=None,
                        help="Neighborhood window size (odd integer). If unset, derived from subsampling factor.")
    parser.add_argument("--neighborhood_kernel", dest="neighborhood_kernel", type=str, choices=["uniform", "gaussian"], default="uniform",
                        help="Neighborhood kernel type.")
    parser.add_argument("--neighborhood_sigma", dest="neighborhood_sigma", type=float, default=None,
                        help="Gaussian sigma for neighborhood kernel; ignored for uniform kernel.")
    parser.add_argument("--da_inference_steps", dest="da_inference_steps", required=False, type=int, default=100,
                        help="Number of diffusion inference steps for data assimilation (default: 100).")
    parser.add_argument("--obs_config", default=str(DEFAULT_OBSERVATION_CONFIG),
                        help="Observation pipeline configuration JSON.")
    args = parser.parse_args()
    if args.run_da and not args.sda_model_path:
        parser.error("--sda_model_path is required when --run_da is set.")
    return args


def main():
    """Main execution function."""
    global logger
    args = parse_arguments()
    logger = setup_logging(args.log_level)

    try:
        # Parse members argument (support space/comma separated and ranges like 0-2)
        def expand_member_arg(m):
            result = []
            for part in m.split(","):
                part = part.strip()
                if "-" in part:
                    start, end = part.split("-")
                    result.extend(list(range(int(start), int(end)+1)))
                elif part != "":
                    result.append(int(part))
            return result
        members = []
        for m in args.members:
            members.extend(expand_member_arg(m))
        members = sorted(set(members))  # Remove duplicates and sort

        # Load preprocessed data and model ONCE
        init_datetime, init_year, init_month, init_day, init_hh = utils.validate_datetime(args.inittime)
        date_str = f"{init_year}{init_month}{init_day}/{init_hh}"
        filedate_str = f"{init_year}{init_month}{init_day}_{init_hh}"
        hrrr_preprocessed_file = f"{args.base_dir}/{date_str}/hrrr_{filedate_str}.npz"
        gfs_preprocessed_file = f"{args.base_dir}/{date_str}/gfs_{filedate_str}.npz"
        data_loader_hrrr = PreprocessedDataLoader(hrrr_preprocessed_file)
        data_loader_gfs = PreprocessedDataLoader(gfs_preprocessed_file)

        # Precompute model_input ONCE
        model_input_hrrr = data_loader_hrrr.get_model_input()
        model_input_gfs = data_loader_gfs.get_model_input()

        # Compute channel counts for input tensor construction
        pl_vars = data_loader_hrrr.metadata["pl_vars"]
        sfc_vars = data_loader_hrrr.metadata["sfc_vars"]
        levels = data_loader_hrrr.metadata["levels"]
        predicted_channels = len(pl_vars) * len(levels) + len(sfc_vars)
        gfs_channels = model_input_gfs.shape[-1]
        static_channels = max(model_input_hrrr.shape[-1] - predicted_channels, 0)

        # Setup TensorFlow environment
        ForecastModel.setup_tf_environment()

        # Construct additional channels for date, lead time, and step
        nlat = model_input_hrrr.shape[1]
        nlon = model_input_hrrr.shape[2]
        date_channel = np.ones((1, nlat, nlon, 7), dtype=model_input_hrrr.dtype)
        lead_channel = np.ones((1, nlat, nlon, 1), dtype=model_input_hrrr.dtype)
        step_channel = np.ones((1, nlat, nlon, 1), dtype=model_input_hrrr.dtype)

        if not args.no_diffusion:
            rand_channel = np.ones((1, nlat, nlon, predicted_channels), dtype=model_input_hrrr.dtype)
            model_input = np.concatenate(
                [
                    model_input_hrrr[:, :, :, :predicted_channels],
                    model_input_gfs[0:1, :, :, :],
                    rand_channel,
                    model_input_hrrr[:, :, :, predicted_channels:],
                    date_channel,
                    step_channel,
                    lead_channel
                ],
                axis=-1
            )
        else:
            model_input = np.concatenate(
                [
                    model_input_hrrr[:, :, :, :predicted_channels],
                    model_input_gfs[0:1, :, :, :],
                    model_input_hrrr[:, :, :, predicted_channels:],
                    date_channel,
                    step_channel,
                    lead_channel
                ],
                axis=-1
            )
        
        # Create WeatherForecaster instance with preloaded data and model
        forecaster = WeatherForecaster(data_loader_hrrr, data_loader_gfs,
                                        args.num_members, members,
                                        args.batch_size, not args.no_diffusion,
                                        args.lead_hours,
                                        predicted_channels=predicted_channels,
                                        gfs_channels=gfs_channels,
                                        static_channels=static_channels,
                                        pmm_alpha=args.pmm_alpha,
                                        noise_rho=args.noise_rho)
        
        # Run data assimilation
        if args.run_da:
            tf.keras.mixed_precision.set_global_policy("mixed_bfloat16")
            sda_model = ForecastModel()
            sda_model.load_model(args.sda_model_path)

            run_data_assimilation(
                forecaster, sda_model, model_input, args
            )

            sda_model.unload_model()
            tf.keras.mixed_precision.set_global_policy("float32")
        else:
            logger.info("Skipping DA.")

        # Run forecast with the main model
        if True:
            model = ForecastModel()
            model.load_model(args.model_path)

            run_weather_forecast(
                forecaster, model, args.lead_hours, model_input, args, args.output_dir
            )

            model.unload_model()
        else:
            logger.info("Skipping forecast.")

        logger.info(f"All forecasts complete.")
        
    except Exception as e:
        logger.error(f"Application failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
