# Observation Processing

This directory defines the configuration and on-disk contracts used to bring observations into HRRRCast data assimilation (DA). The current implementation supports:

- **GOES ABI dense observations** through a complete download, regrid, normalize, serialize, and forecast-loading path.
- **MRMS dense composite reflectivity** through a complete low-latency download, quality pairing, regrid, normalize, serialize, and forecast-loading path.
- **NOAA AWC METAR point observations** through decoded-JSON retrieval, causal report selection, HRRR grid mapping, normalization, serialization, and forecast loading.
- **NOAA MADIS radiosonde point observations** through public hourly archive retrieval, MADIS QC filtering, pressure-level interpolation, normalization, serialization, and forecast loading.
- **NOAA MADIS mesonet point observations** with restriction-aware filtering, receipt-time causality, censored-visibility filtering, and surface-field preparation.
- **NOAA NDBC maritime point observations** from public active-station and real-time standard-meteorological feeds.
- **MADIS archived ACARS point observations** as an access-dependent source enabled by default.
- **NEXRAD Level III VAD/VWP winds** through public native-product retrieval, Product 48 decoding, fit-residual QC, explicit height mapping, normalization, and serialization.
- **MADIS integrated profiler winds** through public hourly archive retrieval, MADIS QC, explicit AGL-to-MSL height mapping, normalization, and serialization.
- **ASCAT ocean-surface winds** through NASA Earthdata CMR discovery, authenticated PO.DAAC NetCDF retrieval, quality filtering, and 10 m U/V preparation.
- **MADIS maritime observations** from public fixed, drifting, and ship reports with receipt-time causality and surface-channel preparation.
- **GOES-R ABI Derived Motion Winds point observations** from the public full-disk `ABI-L2-DMWF` archive, enabled by default with error-calibration caveats.
- **Canonical point and dense observation contracts** for source preparation and forecast adapters. GOES ABI and MRMS use the dense contract; all other listed sources use the point contract.

## Pipeline at a glance

```text
src/observations/default_config.json
                    |
                    v
                    src/get_obs.py
                    / \
                   v   v
        dense source assets   point source assets
          (GOES and MRMS)     (METAR, MADIS, NDBC, etc.)
                   \   /
                    v v
              src/make_obs.py <--- normalization statistics + discovered IC grid
                    |
                    v
                   <source_id>_obs.npz (canonical dense or point archive)
                    |
                    v
                src/fcst.py
              /       |       \
             v        v        v
 GOES prior input  point operators  masked MRMS REFC gradient
              \       |       /
               \      v      /
              score-based DA / forecast
```

The retrieval and preparation CLIs dispatch every source type in the default catalog, including `goes_winds`, `madis_mesonet`, `madis_acars`, `madis_profiler`, `madis_maritime`, `ascat`, `ndbc`, and `nexrad_vwp`. With no `--source` argument, they process every enabled source in configuration order. Repeat `--source` to select one or more source IDs explicitly. Each prepared source writes one self-describing canonical archive named `<source_id>_obs.npz`.

## How to read the source code

Start with `schema.py` for the two output contracts, then read one small source
end to end before opening the larger implementations. `madis_profiler.py` is a
representative point source; `goes.py` is a representative dense source.

Source modules follow the same order:

1. constants describe the provider, supported fields, and QC policy;
2. an asset dataclass records local files and retrieval provenance;
3. `download_*`, `find_local_*`, and `*_asset_from_path` obtain an asset;
4. private readers select and convert source-native reports; and
5. `prepare_*_observations` maps data to model channels and writes a canonical
  point or dense archive.

Underscore-prefixed modules contain shared mechanics rather than source policy.
In particular, `_madis_archive.py` owns MADIS download/cache behavior and
`_madis_common.py` owns repeated MADIS NetCDF decoding. QC thresholds, physical
conversions, report selection, and metadata remain beside the source that
defines them. This separation is intentional: shared file-format mechanics can
be reused, while scientifically meaningful behavior stays visible and testable.

## Directory and file responsibilities

| File | Responsibility |
| --- | --- |
| `config.py` | Validated dataclasses for assimilation windows, individual sources, and the complete pipeline configuration. |
| `default_config.json` | Default source catalog. All listed sources are enabled by default; each remains optional unless `required` is set. |
| `schema.py` | Canonical metadata, point, and dense observation objects plus versioned compressed-NPZ serialization. |
| `grids.py` | Shared HRRR grid loading, point latitude/longitude to fractional `(y, x)` conversion, longitude normalization, and xESMF dense-regridding helpers. |
| `sources/goes.py` | GOES scan discovery/download, geolocation, HRRR regridding, normalization, and dense NPZ creation. |
| `sources/mrms.py` | MRMS reflectivity/RQI discovery and download, sentinel handling, HRRR regridding, quality-aware variance, and dense NPZ creation. |
| `sources/mrms_qpe.py` | MRMS one-hour radar-only or MultiSensor QPE retrieval, accumulation-quality handling, APCP transformation, and dense NPZ creation. |
| `sources/metar.py` | NOAA AWC JSON retrieval, receipt-time-aware selection, unit conversion, fractional-HRRR coordinate assignment, normalization, and point NPZ creation. |
| `sources/madis_raob.py` | NOAA MADIS hourly radiosonde retrieval, gzip/NetCDF validation, QC, pressure interpolation, normalization, and point NPZ creation. |
| `sources/madis_mesonet.py` | MADIS integrated-mesonet retrieval, restrictions, receipt-time/QC filtering, and surface point preparation. |
| `sources/ndbc.py` | NDBC station discovery, real-time and yearly historical standard-met parsing, causal selection, and maritime surface point preparation. |
| `sources/nexrad_vwp.py` | NEXRAD Level III VAD/VWP discovery, download, Product 48 tabular decoding, RMS QC, explicit vertical mapping, and U/V point preparation. |
| `sources/madis_profiler.py` | MADIS profiler retrieval, component QC, explicit model-height mapping, and pressure-channel U/V preparation. |
| `sources/ascat.py` | PO.DAAC ASCAT CMR discovery, Earthdata download, quality filtering, and surface U/V point preparation. |
| `sources/madis_maritime.py` | Public MADIS fixed/moving maritime retrieval, receipt-time filtering, QC, and surface point preparation. |
| `sources/madis_acars.py` | MADIS archived aircraft report retrieval and pressure-level wind/temperature/moisture preparation. |
| `sources/_madis_common.py` | Shared MADIS source validation, scalar/string decoding, fill-value handling, and epoch conversion. |
| `sources/goes_winds.py` | GOES-R full-disk Derived Motion Winds discovery, multi-band download, DQF filtering, pressure mapping, and U/V point preparation. |
| `sources/__init__.py` | Public exports for source-specific implementations. |
| `__init__.py` | Public configuration, schema, and shared grid-operation exports. |
| `../get_obs.py` | Raw-observation retrieval CLI and source-type dispatcher. |
| `../make_obs.py` | Observation preparation CLI and source-type dispatcher. |
| `../fcst.py` | Loads enabled observations and connects them to DA. |
| `../score_based_da.py` | Builds point observation operators and computes masked dense GOES/MRMS clean-state gradients before the denoiser VJP. |
| `../tests/test_observations.py` | Unit tests for configuration, schemas, scan selection, and GOES geolocation helpers. |
| `../tests/test_observation_pipeline_cli.py` | Tests default all-enabled processing, explicit source selection, and per-source prepared output paths. |
| `../tests/test_dense_guidance.py` | Focused TensorFlow tests for masked dense gradients and MRMS channel targeting. |

## Configuration

`ObservationPipelineConfig` loads a versioned JSON object containing a list of `ObservationSourceConfig` entries. Source IDs must be unique.

```json
{
  "schema_version": 1,
  "sources": [
    {
      "source_id": "goes_abi",
      "source_type": "goes_abi",
      "representation": "dense",
      "enabled": true,
      "required": false,
      "variance_scale": 0.2,
      "guidance_scale": 0.1,
      "assimilation_window": {
        "before_minutes": 15,
        "after_minutes": 15
      },
      "options": {}
    }
  ]
}
```

### Common source fields

| Field | Meaning |
| --- | --- |
| `source_id` | Unique logical name. It is also used in prepared filenames such as `<source_id>_obs.npz`. |
| `source_type` | Selects the source implementation. The CLIs implement `goes_abi`, `goes_winds`, `mrms`, `mrms_qpe`, `awc_metar`, `madis_raob`, `madis_mesonet`, `madis_acars`, `madis_profiler`, `madis_maritime`, `ascat`, `ndbc`, and `nexrad_vwp`. The aliases `ndbc_buoy` and `nexrad_vad` are also accepted by the dispatchers. |
| `representation` | Either `dense` for a gridded field or `point` for sparse observations. |
| `enabled` | Whether the source is processed by default and considered by the forecast. Use one or more `--source` arguments to override the default CLI selection. |
| `required` | If true, missing prepared data causes DA to fail. If false, the source is skipped with a warning. |
| `variance_scale` | Positive assimilation-time multiplier for observation-error variance. When an archive has genuine data-derived relative variances, the forecast multiplies them by this scale; otherwise this scale is the source's uniform variance. Preparation never writes this configured value into NPZ files. |
| `guidance_scale` | Non-negative multiplier for this source's SDA likelihood guidance. Point-source scales multiply the per-observation density correction; dense-source scales multiply the dense residual gradient. Set to `0` to disable guidance without disabling preparation. Defaults to `1.0` when omitted. |
| `assimilation_window` | Allowed observation-valid-time minutes before and after analysis time. |
| `options` | Source-specific, JSON-serializable settings. |

Validation rejects unsupported schema versions, duplicate IDs, negative windows, non-positive variance scales, negative or non-finite guidance scales, and non-JSON-serializable options.

### GOES options

The default GOES entry uses:

- ABI bands 7 through 16, in that exact order.
- Product `ABI-L2-MCMIPC`.
- The nearest scan in the assimilation window.
- The operational east satellite unless `options.satellite` explicitly sets GOES 16, 17, 18, or 19.
- Bilinear xESMF regridding to grid ID `hrrr-conus`.
- Three download attempts with a five-second delay.
- One normalization-statistics variable per ABI band.

The `selection` option documents the intended policy, but scan discovery currently always uses nearest-time selection.

### MRMS options

The default MRMS entry uses:

- `MergedReflectivityQCComposite_00.50` composite reflectivity.
- `RadarQualityIndex_00.00` (RQI) quality when a matching product is available.
- A symmetric 15-minute window around analysis time.
- A publication cutoff 30 minutes after analysis. Objects published later are rejected during retrospective replay.
- Nearest-neighbor regridding to preserve reflectivity extrema and coverage boundaries.
- `-99 dBZ` as valid radar coverage with no echo, converted to `clear_air_floor_dbz` before normalization.
- `-999` as missing/no usable coverage, excluded by `valid_mask`.
- A minimum RQI threshold and inverse-quality variance inflation.
- Deterministic clear-air thinning. Echo cells are retained; highly correlated no-echo cells are retained every `clear_air_stride` cells.

RQI is optional by default for operational robustness. If it is absent, metadata identifies the fallback and `default_quality` is used. Set `quality_required` to true to fail instead.

### MRMS QPE options

The separate `mrms_qpe` dense source is enabled by default and uses:

- `RadarOnly_QPE_01H_00.00` as the one-hour accumulated precipitation product.
- `RadarAccumulationQualityIndex_01H_00.00` when a matching quality grid is available.
- A symmetric 15-minute window, bilinear regridding, and the same T+30 publication-time cutoff policy as reflectivity.
- Nonnegative precipitation in millimetres; negative MRMS sentinel values are invalid, while zero is a valid dry observation.
- The model's `log1p` APCP transform before normalization with the training `APCP` statistics.

To test gauge-corrected QPE, set `product` to `MultiSensor_QPE_01H_Pass1_00.00` or `MultiSensor_QPE_01H_Pass2_00.00`. Pass 1 has lower latency; Pass 2 waits longer for additional gauges. Set `quality_product` to `null` unless a quality field appropriate to that selected product has been validated; preparation then uses `default_quality`. These products already include gauge information and should not be combined with a separate gauge-precipitation assimilation term without evaluating correlated errors.

## Canonical prepared-observation contracts

All canonical archives have `schema_version`, `kind`, and JSON metadata fields. Loading uses `allow_pickle=False` and rejects the wrong kind or schema version.

### Shared metadata

`ObservationMetadata` records:

- `source_id`
- `analysis_time`
- `observation_time`
- `grid_id`
- `normalized`
- source-specific, JSON-serializable `attributes`

Naive datetimes are interpreted as UTC when serialized. Prepared observations used by the forecast must be in normalized model space. Optional stored variances must be genuine per-observation estimates or relative variance factors derived from the observation dataset, not configured fallback values.

### Dense observations

`DenseObservationSet` stores:

- `values`: float32 `(batch, y, x, channels)`
- optional `variances`: genuine data-derived scalar, per-channel, or another shape broadcastable to `values`
- `valid_mask`: boolean and broadcastable to `values`; GOES uses `(batch, y, x, 1)`
- optional `latitudes` and `longitudes`: matching `(y, x)` arrays
- optional `quality`: scalar, per-channel, or broadcastable to `values`, bounded by `[0, 1]`
- optional `observation_age_minutes`: scalar or broadcastable to `values`

Values must be finite at valid pixels. When variances are present, they must be finite and positive at valid pixels. Invalid values may be NaN. The GOES forecast adapter replaces invalid values with zero before passing guidance to the model.

### Point observations

`PointObservationSet` groups arrays by model-state channel:

- `locations[channel]`: `(observations, 3)` fractional model-grid coordinates `(y, x, level)`
- `values[channel]`: `(batch, observations)`
- optional `variances[channel]`: genuine data-derived values broadcastable to `(batch, observations)`

Channel indices must be non-negative integers. Every channel must have matching locations and values, and all channels must share a batch size. If variances are present, every channel must have finite positive variances; otherwise all variance arrays are omitted from the archive.

METAR, MADIS radiosonde, MADIS mesonet, MADIS ACARS, MADIS maritime, MADIS profiler, NDBC, NEXRAD VWP, ASCAT, and GOES winds are canonical point sources enabled by default. The forecast generically loads `<source_id>_obs.npz` for every enabled point source, validates its source ID, analysis time, normalization flag, channels, and batch size, then applies the configured `variance_scale`. Genuine stored per-observation relative variances, when available, multiply that scale. The forecast then merges the source arrays before constructing the selected observation operator (`index`, `interp`, or `neighborhood`) and corresponding adjoint.

## NOAA AWC METAR processing

### 1. Retrieval and causal report selection

`download_metar_reports()` uses two providers. Analyses inside the most recent 30 days query the public NOAA Aviation Weather Center Data API at `https://aviationweather.gov/api/data/metar` with decoded JSON output. Older analyses automatically query the Iowa Environmental Mesonet (IEM) ASOS archive at `https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py`. IEM aggregates historical ASOS/AWOS observations from sources including Unidata IDD, NOAA NCEI ISD, and NOAA MADIS. Both requests cover the assimilation window and configured geographic bounding box, and their decoded response and provenance are atomically cached as:

```text
<base_dir>/<YYYYMMDD>/<HH>/awc_metar_<YYYYMMDDTHHMMSSZ>.json
```

For AWC, preparation requires both the METAR observation time (`obsTime`) and, by default, the AWC receipt time (`receiptTime`). A report is eligible only when its observation time is inside the configured window and its receipt time is no later than the end of that window. The eligible report nearest to analysis time is retained for each station; an equal-distance tie prefers the earlier observation. This prevents retrospective assimilation from using an AWC report that had not arrived by the operational cutoff.

The AWC Data API retains only the previous 30 days. When an uncached analysis falls outside that window and `historical_fallback_enabled` is true, retrieval uses the IEM archive instead of retrying AWC. IEM's API permits an all-station request of up to 24 hours, so the configured assimilation window must remain below that limit. IEM does not preserve the original feed receipt timestamp; historical reports use observation time as an estimated receipt time and record that limitation in the cache and prepared metadata. This is suitable for retrospective experiments but cannot provide the same report-arrival causality guarantee as AWC. Existing cached responses remain usable regardless of age.

### 2. Point preparation

`prepare_metar_observations()`:

1. Converts temperature and dewpoint from Celsius to kelvin.
2. Converts wind speed from knots and meteorological direction into eastward/northward metres per second. Variable-direction winds are omitted; calm winds remain zero.
3. Uses reported `slp` for `MSLMA`, converted from hPa to Pa. Altimeter setting is never substituted for sea-level pressure.
4. Reverses AWC `altim` or IEM `alti` through the standard-atmosphere station-elevation reduction to obtain station pressure, then hydrostatically translates it with observed virtual temperature to bilinearly sampled HRRR terrain for `PRES`. Reports with missing temperature/elevation or a station-model terrain difference above the configured limit are omitted.
5. Maps the greatest reported cloud amount to `TCDC` using category midpoints (`SKC=0`, `FEW=18.75`, `SCT=43.75`, `BKN=75`, and `OVC`/vertical visibility `=100` percent). Automated or threshold-based `CLR`, `CAVOK`, `NSC`, and `NCD` reports are omitted rather than treated as exact zero total cloud because they can be right-censored by the reporting limit.
6. Derives `HGTCC` from the lowest BKN, OVC, or vertical-visibility layer. Cloud bases in feet AGL are added to station elevation, converted from geometric MSL height to geopotential metres, and transformed with `log(1 + HGTCC)`.
7. Converts AWC `visib` and IEM `vsby` from statute miles to metres. Capped values such as AWC `10+` are omitted as right-censored; uncensored values are transformed with `log(1 + VIS)` to match the model visibility channel.
8. Projects station latitude/longitude directly into HRRR's Lambert conformal coordinate system and converts projected distance to fractional `(y, x)` grid coordinates. Stations outside the rectangular HRRR domain are rejected; coordinates inside the domain are not rounded or snapped to grid points.
9. Normalizes configured variables with the training statistics.
10. Omits variances because the feed does not provide a genuine error variance for every retained observation; the forecast applies `variance_scale` at assimilation time.
11. Writes station IDs, per-channel observation/receipt times, fractional grid coordinates, pressure-adjustment details, and API provenance in canonical metadata.

Surface channel indices are derived from each configured variable name using the canonical model layout in `observations/channels.py`; observation-source configuration does not duplicate or override that mapping. `options.surface_level` controls the vertical coordinate assigned to surface observations.

## NOAA MADIS radiosonde processing

### Access and retrieval

The MADIS sources use NOAA's unrestricted public service at `https://madis-data.ncep.noaa.gov/madisPublic1/data`. For each hour, retrieval first checks the finalized archive URL under `archive/YYYY/MM/DD/<dataset>/YYYYMMDD_HH00.gz`. If that URL returns HTTP 404, it checks the rolling real-time URL `<dataset>/YYYYMMDD_HH00.gz`. The rolling tree is important for live runs because finalized archive files may appear many hours later even though usable data has already been published outside the archive. `options.realtime_root` configures this fallback and can be omitted to retain archive-only behavior.

Every hour touched by the assimilation window is requested, successfully downloaded payloads are validated as NetCDF, and decompressed files are atomically cached as:

```text
<base_dir>/<YYYYMMDD>/<HH>/madis_raob_<YYYYMMDDTHH0000Z>.nc
```

HTTP 404 from both archive and rolling URLs means that an hourly segment is not published and is skipped. A `.nc.url` sidecar records the URL actually used so provenance remains correct when cached files are prepared later. The source remains optional, so the pipeline continues when none of the requested segments is available. The public radiosonde dataset does not require credentials. `MADIS_USERNAME` and `MADIS_PASSWORD` are supported for an authorized MADIS tier when the endpoint/root is changed accordingly; credentials are read only from the environment.

MADIS commonly receives only part of a radiosonde cycle by roughly HH+54 minutes and most of the remainder by roughly HH+94 minutes. The default two-hour causal lookback accommodates this latency, but an archive file's sounding time is not its original receipt time. Retrospective use therefore cannot exactly reproduce operational arrival causality. Retrieved URLs and retrieval time are retained in prepared metadata.

### QC and pressure-level preparation

Preparation currently reads mandatory-level pressure, temperature, dewpoint, geopotential height, wind direction, and wind speed. MADIS descriptor values `X`, `Q`, and `B` are rejected. Other descriptors, including untested (`Z`) and interpolated (`I`) values, remain eligible; deployments requiring stricter QC should tighten this policy before production use.

For each station, the sounding nearest to analysis time inside the configured window is retained; an equal-distance tie prefers the earlier sounding. MADIS pressure is converted according to its unit metadata to the model level convention in hPa. In the archived MADIS NetCDF files, `tdMan` is dewpoint depression in kelvin rather than dewpoint temperature, so dewpoint is derived as `tpMan - tdMan`. Temperature, height, dewpoint-derived specific humidity, and meteorological wind components are linearly interpolated in log pressure to the model's 20 pressure levels. Interpolation is omitted when the surrounding pressure gap exceeds `maximum_interpolation_gap_hpa`, and no vertical extrapolation is performed. Dewpoint is converted to specific humidity in kg/kg using vapor pressure and observed pressure. Wind is converted to eastward/northward metres per second.

The model channel index is computed from its variable-major pressure layout: `UGRD`, `VGRD`, `VVEL`, `TMP`, `HGT`, and `SPFH`, each with all 20 levels. Those pressure levels are fixed by `observations.channels.PRESSURE_LEVELS_HPA` rather than duplicated in source configuration. Radiosondes do not populate `VVEL`. Values are normalized with per-variable, per-level training statistics. Configured physical-space error standard deviations are divided by the corresponding training standard deviation and squared before storage. Metadata preserves stations, sounding times, levels, variables, interpolation policy, source URLs, and QC policy.

The default uncertainty values are conservative starting points, not reused PREPBUFR weights. They should be calibrated against innovations and should eventually include representativeness, observation-age, terrain, vertical-interpolation, and duplicate-density inflation.

## MADIS integrated mesonet processing

MADIS mesonet preparation applies receipt-time causality, data-restriction policy,
summary QC descriptors, nearest-report-per-provider-station selection, and HRRR
domain filtering. Visibility is read from the native `visibility` field in metres
and uses `visibilityDD` summary QC. Values matching a configured reporting ceiling
are treated as right-censored and omitted rather than assimilated as exact
measurements. Retained values receive the model's `log(1 + VIS)` transform before
normalization.

Station pressure is read from `stationPressure` and mapped to `PRES` after a
hypsometric translation from MADIS station elevation to bilinearly sampled HRRR
orography. Station virtual temperature is held constant across the elevation
difference; valid dewpoint supplies the moisture correction and dry temperature
is used otherwise. Reports without valid temperature/elevation, or whose station
and model elevations differ by more than
`maximum_station_model_elevation_difference_m`, are excluded from `PRES`.

Cloud ceiling height is derived from the lowest `BKN`, `OVC`, or vertical-
visibility (`VV`) entry in `skyCvr`. Its `skyCovLayerBase` height is interpreted
as metres AGL, added to station elevation, converted from geometric height to
geopotential metres MSL, and mapped to `HGTCC` after the model's `log1p`
transform. MADIS integrated mesonet supplies no summary-QC descriptor for these
layer fields, so preparation applies code, range, and consistency checks and
records that limitation in provenance.

`options.visibility_censored_values_meters` lists known ceiling values independent
of provider. `options.visibility_censored_value_tolerance_meters` supplies the
absolute matching tolerance used to accommodate unit conversion and storage
rounding. The defaults were inferred from repeated value spikes in the available
MADIS files and should be revised if reporting behavior changes.

## NEXRAD VAD Wind Profile processing

The default-enabled `nexrad_vwp` source discovers native Level III Product
48 (`NVW`) objects in the anonymous `unidata-nexrad-level3` S3 bucket. It
selects the nearest causally published object for each configured radar,
supports partial radar availability, downloads atomically, and records object
keys, publication times, ETags, and retrieval times in sidecars and a manifest.

Preparation uses `metpy.io.Level3File` to decode either a bare Level III
message or one with a WMO communications header. The Product 48 VAD algorithm
table provides radar coordinates, volume/product times, geometric altitude in
hundreds of feet MSL, U/V in m/s, and fit RMS in knots. Rows with inconsistent
component speed or RMS above `maximum_rms_knots` are rejected. When enabled,
fit RMS is converted to m/s and combined in quadrature with the configured
base U/V error before normalization.

NVW does not report pressure. The implementation therefore does not perform an
implicit standard-atmosphere conversion. `model_level_heights_msl_m` must be
configured explicitly as an object keyed by canonical pressure level, and
`native_altitude_reference` must explicitly be `msl`. Each native level is
assigned to the closest configured model-level height only within
`maximum_height_difference_m`; at most one wind is retained per radar and
pressure channel. The default heights are a representative bootstrap mapping,
not cycle-specific background heights. Replace or validate them against
collocated model geopotential heights and calibrate the RMS/error model before
enabling this source operationally.

## MADIS profiler wind processing

The default-enabled `madis_profiler` source reads the verified public MADIS
path `LDAD/profiler/netCDF/YYYYMMDD_HH00.gz` from the finalized archive or
rolling real-time tree. Hourly files contain
integrated boundary-layer, UHF/VHF, and sodar profiles. Preparation selects the
profile nearest to analysis time per station, with earlier profiles winning
equal-distance ties, rejects MADIS summary descriptors `X`, `Q`, `B`,
and `k`, converts native U/V from knots to m/s, and maps the station to
fractional HRRR coordinates.

Native `levels` are metres above the instrument. Station elevation is added to
obtain MSL height, then winds are assigned only to the nearest explicitly
configured `model_level_heights_msl_m` pressure-to-height mapping within
`maximum_height_difference_m`. No standard-atmosphere pressure conversion is
performed. The same representative-height calibration warning as NEXRAD VWP
applies. MADIS RASS values are virtual temperature and are retained out of the
assimilation path because the current `TMP` operator compares actual
temperature; assimilating RASS requires a virtual-temperature operator or a
validated moisture correction.

## ASCAT ocean-surface wind processing

The disabled-by-default `ascat` source queries NASA Earthdata CMR for active
MetOp-B and MetOp-C `ASCAT*-L2-25km` granules intersecting the assimilation
window and configured CONUS bounding box. CMR discovery is public. NetCDF
payloads are downloaded from the protected PO.DAAC archive using a bearer
token read directly from the configured `token_file`. Credentials are never
written to job scripts, environment variables, or manifests.
Granule identifiers, source URLs, temporal extents, and retrieval time are
preserved for provenance.

For batch forecasts, create `~/earthdata_token.txt` outside the public forecast
directory. The job uses that location by default. To use another location,
change the ASCAT `token_file` option in the observation configuration. The
token remains in the file and is read by Python at download time.

Preparation reads swath latitude, longitude, per-row/per-vector time, wind
speed, oceanographic wind-to direction, and the WVC quality flag. Vectors with
any bit in the configured fatal-quality mask are rejected; the default mask
rejects GMF-distance, redundancy, rain, inversion, ice, land, variational/KNMI
QC, monitoring-event, beam-noise, azimuth-diversity, and insufficient-sigma0
failures. Wind vectors are converted directly to `UGRD10M` and `VGRD10M`,
mapped to fractional HRRR coordinates, normalized, and assigned surface-point
errors. Validate the product's flag distribution, ambiguity selection,
rain-contamination handling, coastal representativeness, and thinning before
enabling this source operationally.

## MADIS maritime processing

The default-enabled `madis_maritime` source reads the public hourly path
`point/maritime/netcdf/YYYYMMDD_HH00.gz` from the finalized archive or rolling
real-time tree. It includes fixed and moored
platforms as well as moving, drifting, and ship reports, supplementing direct
NDBC coverage. Temperature, dewpoint, station pressure, mean-sea-level pressure,
and wind are mapped to the existing surface channels; meteorological wind-from
direction is converted to U/V. Maritime `stationPress` receives the same
station-to-HRRR-terrain hypsometric adjustment and elevation-difference filtering
as integrated mesonet `PRES`.

Native `totalCloudCover` is mapped to `TCDC` by converting tenths to percent.
The maritime product does not provide a summary-QC descriptor for total cloud
cover, so only finite values from zero through ten are accepted and the missing
summary QC is recorded in provenance.

Reports must be observed inside the assimilation window and have
`timeReceived` no later than the end of that window. MADIS descriptor values `X`,
`Q`, `B`, and `k` are rejected. The source is enabled by default, while NDBC is
also enabled. Because portions of the feeds overlap, using both should include
operational cross-source duplicate handling and calibrated maritime errors.

## GOES-R Derived Motion Winds processing

The default-enabled `goes_winds` source reads NOAA's precomputed GOES-R ABI
Derived Motion Winds rather than estimating optical flow locally. It searches
the anonymous public `noaa-goes<satellite>` S3 bucket under
`ABI-L2-DMWF/YYYY/DDD/HH/`, groups the one-file-per-band products by scan-start
time, and selects the nearest causal scan containing every configured band.
The operational GOES-East platform is selected by date unless `satellite` is
set explicitly. Downloads use size-validated cache reuse, `.part` files,
atomic replacement, and configured retries.

Preparation reads `lat`, `lon`, `time`, `pressure`, `wind_speed`,
`wind_direction`, and `DQF` from each NetCDF file. Only `DQF=0` vectors whose
per-vector J2000 timestamp is inside the assimilation window are eligible.
Meteorological speed/direction are converted to eastward and northward winds.
Retrieved pressure is mapped to the nearest configured model level only when
it is within `maximum_pressure_difference_hpa`; no pressure extrapolation is
performed. Vectors outside the HRRR domain are dropped. U/V values and
configured physical error standard deviations are transformed with the
per-level `UGRD`/`VGRD` training statistics before writing a canonical point
archive. Metadata retains source object keys, bands, scan/vector times,
retrieved pressures, satellite, and QC policy.

This source is enabled by default, but vectors from multiple spectral bands can
have correlated or colocated errors. Calibrate U/V uncertainty and
spatial/duplicate-density thinning against innovations before operational use.
It can also be exercised explicitly with `--source goes_winds`.

## GOES processing in detail

### 1. Scan selection and download

`download_nearest_scan()` determines the operational satellite from the analysis date and configured east/west sector, unless a satellite is explicitly configured. It searches every hourly S3 prefix touched by the asymmetric assimilation window and selects the candidate with the smallest absolute time difference. An earlier scan wins a tie.

The downloader:

1. Reuses a local file when its size agrees with remote metadata.
2. Writes to a `.part` file.
3. Checks the downloaded size when remote size is available.
4. Atomically renames the completed file.
5. Retries `OSError` and `RuntimeError` failures according to the source options.

Raw files are placed under:

```text
<base_dir>/<YYYYMMDD>/<HH>/<original GOES filename>.nc
```

### 2. Preparation

`prepare_goes_observations()`:

1. Verifies that the raw scan is inside the configured assimilation window.
2. Reads ABI fixed-grid coordinates and projection metadata from the NetCDF file.
3. Computes latitude/longitude and matches the HRRR longitude convention.
4. Loads the HRRR target grid from GRIB2 or from an NPZ containing `lats` and `lons`.
5. Regrids configured ABI bands with xESMF.
6. Reuses an existing xESMF weight file, or creates one (default: `goes_to_hrrr_weights.nc` beside the output).
7. Normalizes each channel as `(value - mean) / standard_deviation` using training statistics.
8. Marks a pixel valid only when every configured band is finite.
9. Writes a canonical `DenseObservationSet`.

Prepared files are placed under:

```text
<output_dir>/<YYYYMMDD>/<HH>/<source_id>_obs.npz
```

### 3. Forecast consumption

`fcst.py` currently has a GOES-specific dense adapter. It expects:

- source ID `goes_abi`
- file name `goes_abi_obs.npz`
- normalized values
- bands exactly `[7, 8, 9, 10, 11, 12, 13, 14, 15, 16]`
- shape `(model_batch, model_y, model_x, 10)`
- a shared one-channel valid mask

GOES is used as dense prior-network guidance. Point-source adapters supply sparse observations separately through the observation operators in `score_based_da.py`.

## MRMS processing in detail

### 1. Causal product selection and download

`download_nearest_mrms()` searches the public `noaa-mrms-pds` bucket for reflectivity objects inside the configured source window. The default window is symmetric about analysis time. Objects published after the T+30 availability cutoff are rejected. The nearest RQI object within `quality_time_tolerance_seconds` is downloaded alongside reflectivity.

Cached size-matching files are reused. New downloads use `.part` files, size checks, atomic renames, and configured retries. Both raw files are placed under `<base_dir>/<YYYYMMDD>/<HH>/`.

### 2. Dense preparation

`prepare_mrms_observations()`:

1. Reads the gzipped GRIB2 reflectivity and optional RQI grids.
2. Separates physical echoes, valid no-echo cells (`-99`), and missing coverage (`-999`).
3. Converts no echo to a finite clear-air floor while keeping missing cells invalid.
4. Regrids reflectivity, coverage, and quality to the exact HRRR model grid.
5. Applies the minimum quality threshold and deterministic clear-air thinning.
6. Normalizes reflectivity with the training `REFC` mean and standard deviation.
7. When an observed RQI grid is available, stores a relative per-cell variance that increases as quality decreases. Configured fallback quality does not create a variance array.
8. Stores values, validity, RQI/fallback quality, observation age, coordinates, and source/publication provenance in one canonical dense NPZ.

### 3. Forecast consumption

MRMS constrains the model's existing `REFC` surface channel; it is not appended to the GOES prior channels and is not converted to station geometry. The forecast loads its dense values and validity mask. It multiplies an observed-quality-derived relative per-cell variance by `variance_scale`, or uses `variance_scale` uniformly when no observed quality variance was stored, then computes a colocated Gaussian clean-state gradient only for `REFC`. That one-channel gradient is embedded into the complete joint state before the denoiser vector-Jacobian product. Missing or low-quality cells contribute exactly zero gradient, while valid no-echo cells guide `REFC` toward the configured clear-air floor.

Because neighboring radar pixels have correlated errors, `variance_scale` should be tuned conservatively; clear-air thinning and observed-quality-aware relative variance remain active during preparation.

## MRMS one-hour QPE processing

`download_nearest_mrms_qpe()` independently discovers the configured QPE product in the public `noaa-mrms-pds` bucket and optionally pairs it with the configured accumulation-quality product. The GRIB timestamp is treated as the end of the accumulation interval; metadata records both the one-hour start and end.

`prepare_mrms_qpe_observations()` masks negative sentinels while retaining zero precipitation, regrids physical millimetres and quality to the HRRR grid, applies the quality threshold, transforms precipitation with `log1p`, and normalizes it with `APCP` statistics. The resulting `mrms_qpe_obs.npz` targets only the model's existing `APCP` surface channel. It does not append another model channel or create station observations.

## Running the observation pipeline

Run commands from the repository root after activating the environment.

### Download the nearest GOES scan

```bash
python src/get_obs.py 2024-05-06T23 \
  --source goes_abi \
  --base_dir ./data \
  --config src/observations/default_config.json \
  --log_level INFO
```

### Regrid and normalize the scan

```bash
python src/make_obs.py path/to/normalize-stats.nc 2024-05-06T23 \
  --source goes_abi \
  --base_dir ./data \
  --output_dir ./data \
  --config src/observations/default_config.json \
  --weights_file ./data/goes_to_hrrr_weights.nc \
  --log_level INFO
```

Use `--raw_file` to prepare a specific GOES NetCDF file instead of searching the analysis-time directory.

Omit `--source` to download or prepare all enabled sources. `--source` may be repeated to select multiple configured sources. When preparing multiple sources, omit `--raw_file` and `--weights_file`; those options require exactly one selected source.

`make_obs.py` discovers the target grid from the initialization files under `<base_dir>/<YYYYMMDD>/<HH>/`. It accepts either a combined `hrrrcast_<YYYYMMDD>_<HH>_f??.grib2` background or the split HRRR surface/pressure files produced by `get_ics.py`; no separate grid-file argument is required.

### Download and prepare dense MRMS

```bash
python src/get_obs.py 2024-05-06T23 \
  --source mrms \
  --base_dir ./data \
  --config src/observations/default_config.json

python src/make_obs.py path/to/normalize-stats.nc 2024-05-06T23 \
  --source mrms \
  --base_dir ./data \
  --output_dir ./data \
  --config src/observations/default_config.json \
  --weights_file ./data/mrms_to_hrrr_weights.nc
```

The prepared file is `<output_dir>/<YYYYMMDD>/<HH>/mrms_obs.npz`. When `--raw_file` names reflectivity, preparation looks in the same directory for matching RQI.

For QPE, replace `--source mrms` with `--source mrms_qpe` and use a distinct weights file such as `mrms_qpe_to_hrrr_weights.nc`. The prepared file is `<output_dir>/<YYYYMMDD>/<HH>/mrms_qpe_obs.npz`.

### Download and prepare point METAR

METAR is enabled by default. It may also be selected explicitly:

```bash
python src/get_obs.py 2024-05-06T23 \
  --source metar \
  --base_dir ./data \
  --config src/observations/default_config.json

python src/make_obs.py path/to/normalize-stats.nc 2024-05-06T23 \
  --source metar \
  --base_dir ./data \
  --output_dir ./data \
  --config src/observations/default_config.json
```

The prepared file is `<output_dir>/<YYYYMMDD>/<HH>/metar_obs.npz`. `--raw_file` may name either the provenance-wrapped cache produced by `get_obs.py` or a raw AWC JSON report array.

### Enable observations in DA

Pass the desired configuration to the forecast with `--obs_config`. Observation loading occurs only on the DA path (`--run_da`); normal forecast execution does not consume these files. The prepared files must be under the forecast `--base_dir` at `<YYYYMMDD>/<HH>/`.

See `python src/fcst.py --help` for the model, SDA model, and DA arguments required by a particular run.

## Adding observations

There are two common extension paths.

### A. Add a point source

For a new raw format:

1. Add `sources/<name>.py` with typed retrieval and preparation functions. Keep heavy optional imports inside the functions that need them.
2. Parse source-specific settings from `ObservationSourceConfig.options`; validate required options early.
3. Convert physical locations to fractional model-grid `(y, x, level)` coordinates and values to normalized model space.
4. Write one canonical `PointObservationSet` archive to `<output_dir>/<YYYYMMDD>/<HH>/<source_id>_obs.npz`. Include normalized per-observation variances only when the dataset genuinely provides them; never materialize `variance_scale` into the archive.
5. Add exports in `sources/__init__.py`.
6. Add a `source_type` branch in both `../get_obs.py` and `../make_obs.py` (or refactor those `if` statements into a source-handler registry).
7. Verify that the archive's channel indices target the forecast state correctly. No source-specific forecast adapter is needed for a canonical point source: `../fcst.py` loads and merges every enabled `PointObservationSet` generically.
8. Add unit tests for parsing, time-window selection, normalization, coordinates, archive round trips, and malformed input.
9. Add a disabled default configuration entry so deployment-specific configs can opt in safely.

Adding a configuration entry alone is not sufficient: retrieval and preparation must be present in both CLI dispatchers, and prepared channel indices must match the model state.

### B. Add a dense source

1. Implement retrieval and preparation in `sources/<name>.py`.
2. Regrid to the exact model grid and write `DenseObservationSet` with a clear channel-order attribute, normalized values, and valid mask. Include normalized or relative per-cell variances only when they are genuinely derived from the dataset.
3. Export the implementation and add retrieval/preparation dispatcher branches.
4. Add a dense adapter in `../fcst.py`. Dense sources are not interchangeable automatically: GOES targets dedicated prior-network channels, while MRMS directly targets the existing `REFC` state channel.
5. Define how the model consumes the channels. Adding a configuration entry alone cannot change the prior network's expected input channels.
6. Add source and forecast-adapter tests before enabling the source by default.

### Recommended source implementation contract

A source module should keep retrieval separate from preparation. There is no shared `NewSourceAsset`, `download_nearest_observation()`, or `prepare_new_source()` API. Each implementation defines a source-specific immutable asset and descriptive function names. The existing GOES API is one concrete example:

```python
@dataclass(frozen=True)
class GoesScanAsset:
    path: Path
    object_key: str
    scan_time: datetime
    satellite: int


def download_nearest_scan(
    analysis_time: datetime,
    output_directory: str | Path,
    config: ObservationSourceConfig,
    filesystem: ObjectStore | None = None,
) -> GoesScanAsset:
    ...


def find_local_scan(
    directory: str | Path,
    analysis_time: datetime,
    config: ObservationSourceConfig,
) -> GoesScanAsset:
    ...


def prepare_goes_observations(
    asset: GoesScanAsset,
    analysis_time: datetime,
    hrrr_grid_path: str | Path,
    normalization_path: str | Path,
    output_path: str | Path,
    config: ObservationSourceConfig,
    weights_path: str | Path | None = None,
) -> DenseObservationSet:
    ...
```

Other sources use equivalent source-specific APIs. For example, METAR uses `MetarAsset`, `download_metar_reports()`, `find_local_metar()`, `metar_asset_from_path()`, and `prepare_metar_observations()`. Local-discovery functions support normal preparation after a separate retrieval run, while the `*_asset_from_path()` helpers used by most point sources support `make_obs.py --raw_file`. GOES and MRMS instead construct explicit-path assets from filename metadata and related files directly in `make_obs.py`.

Retrieval should preserve provenance, use a temporary file plus atomic rename, validate cached/downloaded assets, and honor the assimilation window. Preparation should validate dimensions and units, normalize values and any genuine data-derived variances consistently, populate metadata, save the canonical archive to `output_path` only after validation succeeds, and return the validated observation object for testing or immediate inspection.

## Testing

The schema and source-helper tests do not require TensorFlow or network access:

```bash
PYTHONPATH=src python -m unittest discover \
  -s src/tests \
  -p 'test_observations.py' \
  -v

PYTHONPATH=src python -m unittest discover \
  -s src/tests \
  -p 'test_observation_pipeline_cli.py' \
  -v
```

For a new source, use an in-memory/fake object store for discovery tests and small synthetic arrays for geometry and NPZ tests. Network downloads and full xESMF regridding are better covered by separate integration tests with fixed fixtures.

## Failure behavior and troubleshooting

- **Unknown source ID:** `ObservationPipelineConfig.get_source()` raises `KeyError`.
- **Known but unsupported source type:** the retrieval/preparation CLI raises `NotImplementedError`.
- **No scan in the window:** discovery or local preparation raises `FileNotFoundError`.
- **Optional prepared source missing:** DA logs a warning and continues.
- **Required prepared source missing:** DA raises `FileNotFoundError`.
- **Wrong normalization statistics:** preparation raises for missing variables, malformed statistics, non-finite means, or non-positive standard deviations.
- **Wrong grid file:** an NPZ grid must contain matching rank-2 `lats` and `lons`; GRIB2 loading requires `pygrib`.
- **Regridding dependency errors:** GOES and MRMS preparation require `xarray` and `xesmf`; downloading requires `s3fs`; MRMS decoding also requires `pygrib`.
- **No valid MRMS cells:** verify sentinel values, target-grid overlap, `minimum_quality`, and RQI availability. Valid no echo is distinct from missing radar coverage.
- **MRMS guidance is too strong:** increase MRMS `variance_scale`, reduce `guidance_scale`, or increase spatial thinning after evaluating scientific impact. Dense guidance assumes diagonal errors even though neighboring radar pixels are correlated.
- **Stale weights:** xESMF reuses the configured weight file based on its existence. Remove it or choose a new `--weights_file` when source/target grids or the regridding method change.
- **GOES forecast shape errors:** the prepared grid, batch size, band order, and mask must match the model assumptions listed above.
- **Point archive errors:** verify identical channel keys across locations and values, matching observation counts, and a common batch size. If genuine variances are present, verify that every channel has finite positive values; otherwise omit every variance key.

Use `--log_level DEBUG` on retrieval/preparation commands and inspect the metadata in the prepared NPZ when diagnosing provenance, scan time, normalization file, or regridding choices.
