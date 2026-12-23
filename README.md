# HRRRCast Live Pipeline

HRRRCast is a neural-network weather forecasting emulator of the High-Resolution Rapid Refresh (HRRRR) model.

This guide focuses on installing the runtime and executing the complete
pipeline. Run commands from the repository root unless stated otherwise.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Run the workflow](#run-the-workflow)
- [Near-real-time launchers](#near-real-time-launchers)
- [Optional runtime configuration](#optional-runtime-configuration)
- [Data assimilation](#data-assimilation)
- [Pipeline stages](#pipeline-stages)
- [Outputs](#outputs)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)

## Requirements

- Linux with Bash, GNU `date`, and GNU `grep` with PCRE support
- Miniconda, Anaconda, or Miniforge
- Git LFS for the model files
- Internet access for the HRRR/GFS downloads and the first Cartopy data download
- A CUDA-capable GPU for practical forecast inference
- Slurm is optional; without it, the rendered jobs run locally with Bash

The Conda environment uses Python 3.10 and TensorFlow 2.15. The data-download,
preprocessing, and plotting stages are CPU workloads. The supplied forecast
Slurm template requests one NVIDIA H100 GPU, but the portable task scripts can
be run on another suitable GPU after adjusting the scheduler resources.

The repository must contain these runtime artifacts:

- `net-diffusion/model.keras` — forecast model
- `net-diffusion/normalize-stats.nc` — normalization statistics
- `net-diffusion/model_da.keras` — data-assimilation model, required only when
  `RUNDA=YES`

The model files are stored with Git LFS. A small text file containing the LFS pointer, not a usable
model.

## Installation

### Get the source and model files

Clone the respository and get model files from Git LFS to the current directory:

```bash
git lfs install
git clone https://github.com/NOAA-GSL/HRRRCast-live.git
cd HRRRCast-live
git lfs pull
```

For an existing checkout, materialize or refresh the model files with:

```bash
git lfs install
git lfs pull
git lfs checkout
```

Verify that the network files are now downloaded and are of size >= 190 Mb:

```bash
ls -l --block-size=M net-diffusion/
```

### Standard environment installation

After obtaining the repository, create and activate the Conda environment:

```bash
conda env create -f environment.yaml
conda activate hrrrcast
```

Verify that the required installed executable are available:

```bash
python -c "import tensorflow as tf; print(tf.__version__)"
```

After `environment.yaml` changes in the future, you can update the environment rather than recreate it:

```bash
conda env update -n hrrrcast -f environment.yaml --prune
```

Cartopy downloads Natural Earth assets on first use. Run one plot while internet
access is available, or pre-populate Cartopy's data directory before executing
plots on an offline compute node.

### Ursa environment installation [Optional]

Pre-installed `hrrrcast` environment files are available on Ursa, and the
workflow activates the configured `hrrrcast` environment automatically. No
additional environment installation is needed when using that environment.

However, if you prefer to install a fresh `hrrrcast` environment in your own Conda installation, run
the provided installer on an Ursa login node. It advertises CUDA 12.0 to Conda
while resolving the environment:

```bash
./install_env_ursa.sh
conda activate hrrrcast
```

Then modify `etc/env.sh` to set `HRRRCAST_CONDA_ROOT` to your conda installation

## Run the workflow

The main entry point is:

```bash
./submit_all.sh [INIT_TIME [LEAD_HOUR [N_ENSEMBLES [N_GPUS]]]]
```

| Argument | Meaning | Default |
|---|---|---|
| `INIT_TIME` | Initialization time in `YYYY-MM-DDTHH` format | Current UTC time minus `CYCLE_LAG_HOURS` |
| `LEAD_HOUR` | Final forecast lead hour | `48` for synoptic cycles; otherwise `18` |
| `N_ENSEMBLES` | Number of forecast members | `1` |
| `N_GPUS` | Number of forecast/plot array slots | `1` |

The environment variables `N_ENSEMBLES` and `N_GPUS` take precedence over their
corresponding positional arguments. For a reproducible fixed or historical run,
provide `INIT_TIME` and `LEAD_HOUR`, and either unset `N_ENSEMBLES` and
`N_GPUS` or set them to the intended counts. The script resolves the repository
root from its own location, so it can be invoked from any working directory.

Example: run a 6-hour, 10-member forecast using two GPU slots:

```bash
./submit_all.sh 2024-05-06T23 6 10 2
```

When `INIT_TIME` is omitted, the workflow selects the UTC cycle
the configured number of `CYCLE_LAG_HOURS` before the current time; the lag
defaults to four hours. When `LEAD_HOUR` is also omitted, synoptic cycles (`00`,
`06`, `12`, and `18`) run to 48 hours and all other cycles run to 18 hours:

```bash
N_ENSEMBLES=18 N_GPUS=3 ./submit_all.sh
```

To keep data outside the source tree:

```bash
DATAROOT=/path/to/hrrrcast-data ./submit_all.sh 2024-05-06T23 6 10 2
```

Before submitting anything, `submit_all.sh` renders every job under
`DATAROOT/logs/`, checks for unresolved template variables, and validates each
script with `bash -n`. When `sbatch` is available, it submits the complete
dependency graph to Slurm. Forecast and member plotting use arrays from `0`
through `N_GPUS - 1`; the portable scripts divide ensemble members among those
slots.

To render and validate all job scripts without submitting or executing them,
set `RENDER_ONLY=YES`:

```bash
RENDER_ONLY=YES ./submit_all.sh 2024-05-06T23 6 1 1
```

When `sbatch` is unavailable, the same command runs the rendered jobs locally
with Bash in dependency order. Local execution is sequential: downloads,
preparation, forecast task indices, plots, ensemble processing, and cleanup run
one at a time. For multiple GPU slots, every task index from `0` through
`N_GPUS - 1` runs in sequence, avoiding multiple GPU processes on the same
workstation. The rendered wrappers remain under `DATAROOT/logs/`; their
`#SBATCH` lines are comments when invoked by Bash.

For two or more members, the workflow also computes ensemble mean, spread, and
probability products. Set `RUNPLOT=NO` to skip all plots. Set `RUNCLEANUP=YES`
with care: cleanup deletes intermediate products under the initialization
cycle directory and preserves only files matching `hrrrcast.*.pgrb2*`.

## Near-real-time launchers

Two convenience scripts run the workflow without fixed initialization or lead
arguments. Each invocation selects the UTC cycle `CYCLE_LAG_HOURS` before the
current time (four hours by default), then runs synoptic cycles to 48 hours and
other cycles to 18 hours:

- `realtime_generic.sh` is the portable launcher. It defaults to one ensemble
  member, one GPU slot, plotting enabled, and cleanup enabled. Run it from the
  repository root, or set `PACKAGEROOT` when invoking it from elsewhere.
- `realtime_ursa.sh` contains the operational Ursa defaults: 18 ensemble
  members, three GPU slots, separate package and data roots, Ursa account/QoS/
  reservation settings, plotting disabled, and cleanup enabled. Review its
  site-specific path and Slurm defaults before installing it in cron.

Run the generic configuration manually with:

```bash
./realtime_generic.sh
```

Both launchers accept environment overrides such as `CYCLE_LAG_HOURS`,
`N_ENSEMBLES`, `N_GPUS`, `PACKAGEROOT`, `DATAROOT`, `RUNPLOT`, `RUNCLEANUP`,
and `RUNDA`. For example:

```bash
N_ENSEMBLES=4 N_GPUS=2 RUNPLOT=NO ./realtime_generic.sh
```

When scheduling either launcher, allow enough time between invocations to
avoid overlapping runs for the same cycle and direct cron output to a log so
submission failures are retained.

## Optional runtime configuration

No environment variables are required for the usual configured run. The
defaults select `URSA` when `sbatch` is available and `GENERIC` otherwise, find
the `hrrrcast` Conda environment, and use `wgrib2` from `PATH`. If one of those
assumptions is wrong, the resulting error identifies the setting to override.

The submission script and rendered jobs support these environment overrides:

| Variable | Purpose | Default |
|---|---|---|
| `ENVMODE` | Machine setup: `URSA`, `OPN`, or `GENERIC` | `URSA` when `sbatch` exists; otherwise `GENERIC` |
| `HRRRCAST_CONDA_ROOT` | Conda installation root containing `etc/profile.d/conda.sh` | Site path for `URSA`/`OPN`; auto-discovery for `GENERIC` |
| `HRRRCAST_CONDA_ENV` | Conda environment name | `hrrrcast` |
| `WGRIB2` | `wgrib2` command or executable path | `wgrib2` |
| `ACCNR` | Slurm account for CPU jobs | `gsd-hpcs` |
| `FCST_ACCNR` | Slurm account for forecast jobs | Value of `ACCNR` |
| `FCST_QOS` | Forecast Slurm QoS | `gpuwf` |
| `FCST_RESERVATION` | Optional forecast reservation | Empty |
| `CYCLE_LAG_HOURS` | Select a default UTC initialization cycle this many hours ago | `4` |
| `N_ENSEMBLES` | Override the positional ensemble-member count | Positional argument or `1` |
| `N_GPUS` | Override the positional forecast/plot slot count | Positional argument or `1` |
| `PACKAGEROOT` | Repository root | Directory containing `submit_all.sh` |
| `DATAROOT` | Download, intermediate, output, and log root | Value of `PACKAGEROOT` |
| `RUNPLOT` | Render and run plots: `YES` or `NO` | `YES` |
| `RUNCLEANUP` | Remove intermediate files after the workflow: `YES` or `NO` | `NO` |
| `RUNDA` | Download, prepare, and assimilate observations: `YES` or `NO` | `NO` |
| `RENDER_ONLY` | Render and validate jobs without submitting or executing them | `NO` |

The job templates in `jobs/` contain Ursa-oriented partitions and resource
requests. Before submitting on another Slurm cluster, update their `#SBATCH`
partition, GPU, QoS, memory, and CPU directives for that system. The scientific
commands are kept separately in `scripts/` and contain no scheduler directives.

## Data assimilation

Set the `RUNDA` environment variable to `YES` to enable observation download,
preparation, and score-based data assimilation:

```bash
RUNDA=YES ./submit_all.sh 2024-05-06T23 6 1 1
```

This additionally runs:

1. `job-get-obs.sh` with the other download jobs.
2. `job-make-obs.sh` after both HRRR IC and observation downloads succeed.
3. Forecast jobs with `--run_da` and `net-diffusion/model_da.keras`.

Observation sources and availability windows are configured in
`src/observations/default_config.json`. Some MADIS sources use
`MADIS_USERNAME` and `MADIS_PASSWORD`. Sources that are unavailable at a given
analysis time may be optional according to the configuration. See
`src/observations/README.md` for source-specific credentials, behavior, and
manual commands.

## Pipeline stages

| Stage | Main program | Dependency |
|---|---|---|
| Download HRRR initial conditions | `src/get_ics.py` | None |
| Download GFS boundary conditions | `src/get_bcs.py` | None |
| Download observations (optional) | `src/get_obs.py` | None |
| Prepare initial conditions | `src/make_ics.py` | HRRR download succeeds |
| Prepare boundary conditions | `src/make_bcs.py` | GFS download succeeds |
| Prepare observations (optional) | `src/make_obs.py` | HRRR and observation downloads succeed |
| Forecast | `src/fcst.py` | All enabled preparation jobs succeed |
| Plot members (optional) | `src/plot.py` | Forecast array succeeds |
| Compute ensemble products | `src/compute_pmm.py` | Forecast output becomes available |
| Plot ensemble products (optional) | `src/plot.py` | Ensemble processing succeeds |
| Cleanup (optional) | `scripts/cleanup.sh` | Final enabled downstream job finishes |

The batch workflow accounts for GFS publication latency using a four-hour
window. For recent initialization times it selects an older available GFS cycle;
initializations at least four hours old use no cycle delay.

## Outputs

Cycle-specific inputs and outputs are stored beneath:

```text
DATAROOT/YYYYMMDD/HH/
```

Important products include:

- Prepared initial conditions: `hrrr_YYYYMMDD_HH.npz`
- Prepared boundary conditions: `gfs_YYYYMMDD_HH.npz`
- Prepared observations: `<source_id>_obs.npz`
- Member NetCDF: `hrrrcast_mNN_fHH.nc`
- Ensemble NetCDF: `hrrrcast_avg_fHH.nc` and `hrrrcast_spr_fHH.nc`
- Member GRIB2: `hrrrcast.mNN.tCCz.pgrb2.fHH`
- Ensemble GRIB2: `hrrrcast.avg.tCCz.pgrb2.fHH`, plus spread and probability products
- Plots: `mem<product>_leadHHh/`
- Rendered jobs and Slurm logs: `DATAROOT/logs/`

Here `NN` is the zero-padded member number, `CC` is the initialization cycle
hour, and `HH` is the zero-padded forecast lead hour.

## Troubleshooting

### `sbatch` is not available

This is expected on a workstation. The job scripts are still rendered under
`DATAROOT/logs/` and are executed locally in dependency order.

### Conda cannot be initialized

Use `ENVMODE=GENERIC` and set `HRRRCAST_CONDA_ROOT` to the installation root,
not the environment directory. The expected initialization file is:

```text
$HRRRCAST_CONDA_ROOT/etc/profile.d/conda.sh
```

### A model file is only a few bytes

It is probably a Git LFS pointer. Materialize the model files:

```bash
git lfs pull
git lfs checkout
```

### Slurm rejects a partition, QoS, account, or GPU request

The supplied `jobs/` templates target the configured NOAA environment. Override
account/QoS variables where sufficient, or edit the `#SBATCH` directives to
match the destination cluster.

### Cartopy fails on an offline node

Allow one plotting run to download Natural Earth assets before moving to the
offline node, or copy a populated Cartopy data directory and configure Cartopy
to use it.

### GPU memory is exhausted

Reduce the number of members assigned to a GPU by increasing `N_GPUS`, or
adjust the forecast batch/resource settings for the available accelerator.

## License

MIT License. See [LICENSE](LICENSE).

## Citation

If you use HRRRCast in research, please cite:

```bibtex
@misc{abdi2025hrrrcastdatadrivenemulatorregional,
    title={HRRRCast: a data-driven emulator for regional weather forecasting at convection allowing scales},
    author={Daniel Abdi and Isidora Jankov and Paul Madden and Vanderlei Vargas and Timothy A. Smith and Sergey Frolov and Montgomery Flora and Corey Potvin},
    year={2025},
    eprint={2507.05658},
    archivePrefix={arXiv},
    primaryClass={physics.ao-ph},
    url={https://arxiv.org/abs/2507.05658}
}
```
```bibtex
@misc{abdi2026operationaldatadrivenregionalweather,
    title={Towards operational data-driven regional weather forecasting: extreme-event skill and near-real-time verification with HRRRCast}, 
    author={Daniel Abdi and Isidora Jankov and Vanderlei Vargas and Paul Madden and Emily Carpenter and Travis Wilson and Jeff Hamilton and Molly Smith and Lindsay Blank and Linlin Cui and Jun Wang and Matthew Mahalik},
    year={2026},
    eprint={2610.36186},
    archivePrefix={arXiv},
    primaryClass={physics.ao-ph},
    url={https://arxiv.org/abs/2610.36186}, 
}
```

For questions or problems not covered here, open an issue in this repository.
