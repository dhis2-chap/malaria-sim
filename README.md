# malaria-sim

A Python library that simulates monthly or weekly malaria cases at health facilities, for training and testing
forecasting models. It simulates `disease_cases` from `rainfall`, `mean_temperature` and `population` with a
mechanistic model of P. falciparum transmission between people and mosquitoes, in which climate acts through the
mosquito and parasite parameters. Reporting and observation noise are layered on top. The simulator is written in
[NumPyro](https://num.pyro.ai) as a pipeline of modules, each with its own priors, so the people who know each part
(climate effects, transmission, interventions, spatial structure, reporting, noise) can set its priors
independently. Because the data-generating process is known, the output can be used to test forecasting models
and, with broad priors, to generate training corpora for pretraining them.

Input and output use the [Chap](https://github.com/dhis2-chap/chap-core) dataset layout: one row per `location`
and `time_period` (`2015-01` for months, `2015-W01` for weeks), with the coordinates of each location taken from a
GeoJSON file of polygons.

## Usage

```console
uv sync
uv run python scripts/make_covariates.py output/facilities --n-facilities 500 --n-years 10
```

```python
import pandas as pd
from malaria_sim import load, simulate_dataset, save_checkpoint
from malaria_sim.space import facility_coordinates

df = pd.read_csv("output/facilities.csv")
coords = facility_coordinates("output/facilities.geojson")
seed, priors = load({"seed": 1, "larval_capacity": 0.3}, priors_file="examples/broad_priors.yaml")
simulated, checkpoint = simulate_dataset(df, coords, priors, seed, truth=True)
save_checkpoint(checkpoint, "output/world_1.npz")
```

`simulated` has a `disease_cases` column (missing where a facility did not report) and, with `truth=True`, every
module's output as `true_*` columns. `uv run python scripts/plot_simulation.py <simulated.csv> <out.png>` plots
cases and rainfall per facility.

To simulate several worlds drawn from the priors, with the ground truth:

```console
uv run python -m malaria_sim worlds output/facilities.csv output/facilities.geojson output/worlds \
    --priors examples/broad_priors.yaml --n-worlds 10
```

This writes, for each seed, `world_<seed>.csv` (the dataset with every module's output as `true_*` columns),
`world_<seed>.yaml` (the parameter values drawn) and `world_<seed>.npz` (a checkpoint to continue it).

## Covariates (`scripts/make_covariates.py`)

`uv run python scripts/make_covariates.py --help` lists every argument with its default. `--period week` writes ISO weeks
(`2015-W01`) instead of months; the climate arguments are in months either way, and weekly rainfall is noisier.

- **Facilities** are placed in clusters (think districts) inside a bounding box (`--bbox`, `--n-clusters`,
  `--cluster-spread-deg`) and named `facility_<n>`. Each gets a small square polygon, from which the simulator reads
  its coordinates.
- **Rainfall** has one rainy season a year (`--rain-peak-month`, `--rain-season-sd-months`) with a yearly total
  (`--annual-rainfall`) that can change with latitude (`--rainfall-gradient`), plus year-to-year anomalies in total
  and timing and monthly noise.
- **Temperature** follows an annual cycle (`--mean-temperature`, `--temperature-amplitude`, `--hottest-month`) with
  yearly anomalies, warming and monthly noise.
- **Population** is log-normal around `--population-median`, growing at `--population-growth` a year.

## Modules

The modules in `malaria_sim/modules/` run in this order. Each has its own prior file in
`malaria_sim/priors/<module>.yaml`, and its docstring describes the model in full.

| Module | Inputs → outputs | Model |
|---|---|---|
| `climate` | temperature, rainfall → mosquito and parasite parameters, larval `habitat` | Thermal performance curves for biting, egg laying, larval survival and development, parasite development, vector competence and adult survival; rainfall fills a draining pool of standing water that sets the larval habitat |
| `interventions` | calendar → multipliers on biting, mosquito mortality and infection, `irs_effect` | Bed net campaigns with decaying coverage; indoor residual spraying rolled out to the highest-priority locations, in rounds with decaying insecticide, and withdrawn; seasonal malaria chemoprevention |
| `dynamics` | the above, population → `incidence`, `clinical_incidence`, `prevalence`, `eir` | Larvae with density dependence; adult mosquitoes susceptible, incubating (three stages) and infectious; people susceptible, in the liver stage, clinical (treated or not), asymptomatic and clinically immune, with waning immunity, imported infections, births and deaths; autocorrelated noise on the larval habitat, partly shared between places (`habitat_noise_shared`, smooth over `habitat_noise_range_km`) |
| `reporting` | incidence → `expected_reported`, `is_reported` | Case confirmation and its trend, test-kit stockouts, completeness, reporting outages, facilities that start late and facilities that close |
| `noise` | expected reported → `cases` | Negative binomial counts and data-entry outliers |

`malaria_sim/space.py` provides the spatial structure: parameters that vary between facilities can have a
spatially smooth part, drawn from a Gaussian process over the facilities' distances.

`incidence` is the clinical cases treated at the facility, the cases it can report. Because immunity builds up
with exposure, clinical incidence levels off as transmission rises, while prevalence and the entomological
inoculation rate (`eir`) keep rising; below a threshold of mosquito density, local transmission dies out and only
imported cases remain. Seasonality is strongest at moderate transmission. When spraying stops, transmission
returns to people whose clinical immunity has waned, so cases rebound above their level before spraying for a
year or two.

Modules pass named arrays to each other and nothing else, so a module can be replaced by another with the same
inputs and outputs: pass a different `pipeline` to `malaria_sim.simulate_dataset`. A P. vivax model with relapses
from the liver, for example, would replace `dynamics`.

The thermal curve parameters in `priors/climate.yaml` are approximate and must be checked against the published
fits (Mordecai et al. 2013, Ecology Letters 16:22-30) before the simulator is used for research. The default
`larval_capacity` is calibrated to give about 20 infectious bites per person a year with the covariates from
`scripts/make_covariates.py`.

## Calibrating reporting without climate

`LATENT_PIPELINE` (`latent_incidence`, `reporting`, `noise`) needs no covariates and no coordinates, only the
facilities, the periods and each facility's parent. `latent_incidence` gives every facility a level and every
parent a curve over time (a season plus autocorrelated anomalies, or the observed parent totals when the data has
a column `incidence_shape`). Facilities of a parent share the curve, so what differs between them is left for
`reporting` to explain. Reporting changes common to a whole parent or to all facilities cannot be told from
incidence this way.

`malaria_sim/summary.py` computes summary statistics that compare each facility with the other facilities of its
parent: zeros where cases were expected, runs of zeros and their lengths, late starts, and the spread and
persistence of log(count / expected). Missing values count as zero, because exports often do not tell the two
apart.

```
uv run python scripts/split_calibration.py facility.csv   # writes facility_calibration.csv and facility_test.csv (last year)
uv run python scripts/compare_reporting.py facility_calibration.csv child_to_parent.csv --n-worlds 5 [--priors FILE] [--observed-shape]
```

The second command prints the statistics of the observed data beside those of worlds drawn from the priors.

`scripts/calibrate_reporting.py` then estimates the facilities' levels and the reporting and noise parameters by
approximate Bayesian computation (`malaria_sim/calibration.py`): it simulates with parameters drawn from the
ranges in `examples/reporting_calibration.yaml`, keeps those whose statistics come closest to the observed ones,
and repeats around them for several rounds. The parents' curves are taken from the observed parent totals.

```
uv run python scripts/calibrate_reporting.py facility_calibration.csv child_to_parent.csv output/reporting --test facility_test.csv
```

It writes the kept parameter sets (`posterior.csv`), their medians and intervals (`parameters.csv`), the medians
as a priors file (`posterior.yaml`), and the observed statistics beside simulations from the posterior, on the
calibration periods (`fit_calibration.csv`) and on the held-out ones (`fit_test.csv`).

## Priors

A parameter in a prior file is one of:

```yaml
dispersion: 5.0                                          # fixed
dispersion: {dist: lognormal, median: 5.0, sigma: 0.5}   # drawn from a distribution
larval_capacity:                                         # varies between facilities
  value: {dist: lognormal, median: 0.15, sigma: 0.8}
  facility: {sd: 0.8, scale: log, spatial_fraction: 0.6, range_km: 75}
```

Distributions: `normal` (`loc`, `scale`), `lognormal` (`median`, `sigma`), `halfnormal` (`scale`),
`uniform` (`low`, `high`), `randint` (`low`, `high`, inclusive), `beta` (`mean`, `concentration`) and
`choice` (`values`). Any number inside a spec can itself be a spec. A varying parameter is shifted per
facility on its `scale` (`log`, `logit` or `identity`) by a normal deviation with standard deviation `sd`;
the share `spatial_fraction` of its variance is spatially smooth with length scale `range_km`.

Every prior becomes a NumPyro sample site named `<module>.<parameter>`. One run draws one **world**: all of
these, including each facility's own values, picked by the seed. The defaults are mostly fixed values, so they
describe one kind of setting; broad priors such as `examples/broad_priors.yaml` give a different world for each
seed, as a training corpus needs. A country's narrowed priors would be another such file. Because the simulator
is a NumPyro model, `numpyro.handlers.substitute` and `condition` can fix any site, and the same model can be
fitted to real data.

`load(options, priors_file)` applies a priors file, then flat options `{parameter: value}`: a plain number sets
the parameter's value and keeps its variation between facilities; a dict replaces its whole spec.

## Monthly and weekly data

The simulator reads the period type from the data. The transmission model runs in steps of about a day (30 per
month, 7 per week) with the covariates held constant within a period. Rates and durations in the reporting priors
are given in months and converted to periods.

## Continuing a simulation

`simulate_dataset` returns a checkpoint with the world and the state of every module (the people and mosquitoes
in each compartment, the water pool, ongoing stockouts and outages) after the last period; `save_checkpoint` and
`load_checkpoint` write and read it as `.npz`. Pass it as `checkpoint=` to a later run with the following periods
to continue the same world from there: the parameter values and transmission state
carry over, and per-period randomness (habitat noise, missed reports, counts) is drawn afresh with that run's
seed. Without per-period habitat noise, a continued run reproduces exactly the incidence of one run over all
periods.

Without a checkpoint, the transmission model first runs `burn_in_years` of the first year's climate, so it starts
near its seasonal equilibrium. Rows that already have `disease_cases` keep their values.

## Dengue (`malaria_sim/dengue/`)

A second disease on the same framework, not yet released. It uses its own climate and dynamics modules and the
malaria simulator's `reporting` and `noise` modules, with default priors in `malaria_sim/dengue/priors/`:

```python
from malaria_sim import dengue
from malaria_sim.model import run

arrays, checkpoint = run(ctx, dengue.default_priors(), seed, pipeline=dengue.PIPELINE)
```

- **Climate** (`dengue/climate.py`): temperature sets the *Aedes aegypti* and virus traits through the thermal
  performance curves of Mordecai et al. 2017 (*PLoS NTD* 11:e0005568; the fitted values as reproduced by Caldwell
  et al. 2021, *Nat Commun* 12:1233). The traits are biting rate, eggs, larval survival and development, adult
  lifespan, extrinsic incubation, and the two transmission probabilities. Transmission is possible between about
  18 and 34 C, with a peak near 29 C. Rainfall fills container habitat on top of a permanent part, which stands
  for stored water.
- **Dynamics** (`dengue/dynamics.py`): mosquitoes as in the malaria model, with one incubation and infectious
  class per serotype.
  - People are naive, or have had one or two infections. Four serotypes circulate.
  - After a first infection, people are protected against all serotypes for a while (Reich et al. 2013, *J R Soc
    Interface* 10:20130414; Wearing & Rohani 2006, *PNAS* 103:11802), then are susceptible to the other three.
    After a second infection they are immune to all.
  - 18% of first and 41% of second infections are symptomatic (Clapham et al. 2017, *PLoS NTD* 11:e0005926).
  - Births replenish the naive.
  - Imported infections per serotype, with noise partly shared between locations, reseed serotypes and shift the
    2-4 year cycles.
- **Reporting:** the malaria simulator's reporting module, applied to symptomatic cases. By default about 12% of
  symptomatic cases are reported (Undurraga et al. 2013, *PLoS NTD* 7:e2056), with no test-kit stockouts.

The output is the reported cases, `cases`. The other outputs are `incidence` (symptomatic cases), `infections`,
`naive_share` and `seroprevalence`. `tests/test_dengue.py` checks that outputs are finite, that people are
conserved, that a cold climate cuts transmission, and that a run can continue from a checkpoint.

### Dengue on a daily grid (`malaria_sim/dengue/grid.py`)

The same model can run on grid cells instead of org units, one step a day with each day's weather:

```python
from malaria_sim.dengue import grid
arrays, checkpoint = grid.run(cells, units, unit_of_cell, dengue.default_priors(), seed=1)
```

- `cells` is a `Context` whose periods are days (`YYYY-MM-DD`), with `rainfall` (mm a day), `mean_temperature` and
  `population` per cell, for example from gridded data such as CHIRPS and ERA5-Land. A cell must lie in one org
  unit, so cut grid squares at org unit borders.
- `units` is a `Context` of the org units by their own periods (months or weeks), covering the same days.
- `unit_of_cell` gives each cell's org unit.

The `climate` and `dynamics` modules run on the cells. Symptomatic cases are summed to org units and periods,
and the `reporting` and `noise` modules apply there. The arrays are by org unit and period, plus
`cell_incidence` by cell and day. `Context` accepts daily periods for this (`YYYY-MM-DD`, one step a day).
`tests/test_dengue_grid.py` checks that cell cases sum to the org units' cases.

## Daily gridded malaria (`malaria_sim/grid.py`)

`malaria_sim.grid` simulates transmission in every populated cell of a raster, one step a day, from daily
gridded rainfall and temperature and a population raster. It gives the true daily `prevalence` (share infected),
`incidence` (treated clinical cases), `clinical_incidence` and `eir` of each cell as (time, y, x) rasters, with
no reporting. Install the optional dependencies (xarray, Icechunk, Zarr, h5netcdf) with `--extra grid`:

```console
uv run --extra grid python scripts/simulate_grid.py output/grid/world_1.nc \
    --rainfall chirps3_precipitation_daily.icechunk \
    --temperature era5land_temperature_mean_daily_cds.icechunk \
    --population SEN_2024_1km.nc --seed 1
uv run --extra grid --group dev python scripts/plot_grid.py output/grid/world_1.nc output/grid/world_1.png
```

This writes the rasters (`.nc`, or `.zarr`), a checkpoint to continue the same world (`.npz`, passed back with
`--checkpoint` and covariates that start the next day) and the priors used (`.yaml`). `--set NAME=VALUE` and
`--priors FILE` change the priors as elsewhere; `--bbox` crops; `--all` also writes the climate and intervention
arrays.

`malaria_sim/rasters.py` reads Icechunk repositories, Zarr stores and netCDF files and puts them on one grid,
that of the rainfall by default (`--grid temperature` for the coarser one): coarser sources are interpolated
bilinearly (after filling the sea from the nearest land cells), finer ones averaged, and population summed into
the cells. Cells with fewer than `--min-population` people, or outside the rainfall data, are not simulated.

Each cell is a location of the usual pipeline (`climate`, `interventions`, `dynamics`). A parameter that varies
between locations varies between cells; its spatially smooth part is drawn on the grid by FFT (`space.Grid`),
as is travel between cells (`mobility`), so ten thousand cells need no distance matrix. `grid_priors.yaml` makes
the variation between cells spatially smooth only: the facility defaults give every location its own independent
deviation, which speckles a map of adjacent cells. Senegal at 0.05 degrees (6,571 populated cells, 2022-2026)
takes about 15 seconds and 2.3 GB.

**Towns and cities.** `rasters.load` classifies the 1 km population pixels by the GHSL Degree of Urbanisation
rules (urban centres: contiguous pixels of at least 1,500 people per km2 holding at least 50,000 people; urban
clusters: at least 300 per km2 and 5,000 people; the method of the GHS-SMOD layer, applied to the population
raster itself, so no other data is needed) and gives each cell the share of its people in each. In `dynamics`,
larval habitat per person is then the mean over the cell's people of 1 (rural), `periurban_habitat_factor` and
`urban_habitat_factor`. On the grid these default to 0.3 and 0.1: urban EIR in Africa is roughly a tenth of
rural (Hay et al. 2005; Kabaria et al. 2016). They stay 1 for facilities, whose catchments have no urban share.
Regional case data cannot tell them apart from the region multipliers, so `calibrate_grid.py` holds them fixed.
For Senegal the classification puts 45% of people in urban centres and 21% in other urban clusters.

With `built_share` in the covariates (the share of a cell's land that is built up, from a land cover map) the
capacity is further multiplied by `built_habitat_factor ** built_share ** built_shape` (factor 1 by default: no
effect). With `water_share` (the share that is open water or wetland) a share `water_habitat` of the rain-fed
habitat becomes permanent where a cell is at water, `1 - exp(-water_share / water_reach_share)`: more
transmission and a flatter season (0 by default).

Five more optional layers, each without effect at its default: `relief_m` (the standard deviation of height
inside a cell) multiplies the capacity by `relief_habitat_factor ** (relief_m / 100)` (steep ground drains);
`valley_share` (flat valley bottom) by `1 + valley_habitat * (1 - exp(-valley_share / valley_reach_share))`;
`improved_housing` (the share of improved houses) by `1 - improved_housing * (1 - improved_house_exposure)`
(fewer bites indoors); `lift_m` (how much higher people's houses stand than the ground the temperature is
for) cools the temperature by `lapse_rate` C per km; and `travel_minutes` (to the nearest health facility)
lowers care seeking to `care_far_share + (1 - care_far_share) * exp(-travel_minutes / care_travel_minutes)`
of its value. With `place_normalised: 1` the relief, valley and housing factors together, and the care
factor, are divided by their mean over people: they then move habitat and care between cells and leave the
level to `larval_capacity` and `treatment_seeking`.

**Travel, chemoprevention and water.** Besides travel to nearby cells (`mobility`), a share `national_travel` of
exposure is the population-weighted force of infection of the whole area (long trips), so places without local
transmission get cases when and where transmission elsewhere is high. Seasonal malaria chemoprevention applies
where the static covariate `smc_coverage` says it is given. Rain-fed habitat can follow two pools of water, a
fast one (`water_memory_days`, puddles) and a slow one (`slow_water_share`, `slow_water_memory_days`: flood
plains, river margins, irrigated fields).

**Calibration.** `scripts/calibrate_grid.py` fits the simulator to reported cases by region (a Chap CSV and its
GeoJSON). A habitat multiplier per region sets each region's level (cases per 1,000 a year): it stands for what
the covariates miss, so it holds for the period and places fitted. Global parameters (the rain-to-habitat
settings, imports, long-distance travel, immunity and, with `--smc-regions`, the effect of SMC) are fitted to
what the multipliers cannot absorb: each region's seasonal pattern, its good and bad years, the floor where
there is no local transmission, and how many clinical cases high transmission gives. For each point of the
global parameters the multipliers are refitted to convergence; the search is a Latin hypercube and Nelder-Mead
on the coarser temperature grid, with one seed and no spread between cells, and the multipliers are refitted on
the simulation grid at the end. Urban factors cannot be told from the multipliers with regional data, so they
are fixed (0.1 and 0.3, from the literature on urban malaria). It writes a priors file and the static
covariates to simulate with:

```console
uv run --extra grid --group dev python scripts/calibrate_grid.py output/grid_calibration \
    --rainfall ... --temperature ... --population ... \
    --cases chap_SEN_admin1_monthly.csv --regions chap_SEN_admin1_monthly.geojson --years 2022 2024 \
    --smc-regions Kédougou Kolda Tambacounda Sédhiou --set smc_start_year=2000 smc_first_month=8 smc_last_month=11
uv run --extra grid python scripts/simulate_grid.py output/grid/senegal.nc --rainfall ... --temperature ... \
    --population ... --priors output/grid_calibration/priors.yaml \
    --static habitat_multiplier=output/grid_calibration/habitat_multiplier.nc \
             smc_coverage=output/grid_calibration/smc_coverage.nc
uv run --extra grid --group dev python scripts/validate_grid.py output/grid/senegal.nc \
    --cases chap_SEN_admin1_monthly.csv --regions chap_SEN_admin1_monthly.geojson --fitted 2022 2024 \
    --out output/grid/validation
```

`validate_grid.py` compares the simulation with the reported cases by region and month, in the fitted years and
after them, and plots them. Simulating with the calibrated file reproduces each region's fitted level, because
`--within-region-sd` defaults to 0. Raising it gives a different world for each seed, but near the threshold of
transmission cases respond steeply to habitat, so a region's level can then move several fold between seeds.

**Viewing it on a map (`scripts/export_ogs.py`).** An [Open Geo Service](https://github.com/dhis2/open-climate-service)
instance can serve the simulation beside the climate data it was driven by, and show it on its own map page. The
script writes the instance's two halves and adds no plugin code: one NetCDF a month under
`<instance>/cache/<variable>/`, in the layout its `CachedDailyPlugin` already reads, and a dataset template in
`<instance>/plugins/rasters/`. Prevalence is written as a percentage.

```console
uv run --extra grid --group dev python scripts/export_ogs.py output/grid/senegal.nc ~/path/to/ogs-instance
curl -s -X POST localhost:9000/ingestions -H 'content-type: application/json' -H 'Prefer: respond-async' \
    -d '{"dataset_id": "malaria_prevalence_simulated", "start": "2022-01-01", "end": "2026-09-30"}'
```

The instance picks the template up on reload; the ingestion then builds the GeoZarr store and publishes it, and
the dataset appears on `/map` and in `/stac`. `--variable` exports something else (`incidence`, `eir`), and
`--dataset-id` names the data source. Because the service's render definition rescales linearly, the template's
`display.range` is set to the 90th percentile rather than the maximum: prevalence is skewed, and scaling to the
maximum leaves most of the map blank.

**What the grid model does not have.** Worth knowing before trusting a number:

- **No age structure.** Everyone has the same immunity and the same chance of a clinical episode, so
  `prevalence` is an all-age parasite prevalence, not the PfPR(2-10) of survey maps, and the age pattern of
  cases is absent.
- **A cell is one well-mixed population.** Transmission inside a 5 km cell is homogeneous, while real
  transmission is patchy at the scale of a compound; this makes the model too sharp around the threshold where
  transmission dies out, and sensitive to the spread between cells.
- **Interventions are not driven by data.** Nets, spraying and chemoprevention follow the calendar in
  `interventions` and the static `smc_coverage`; a campaign that actually happened must be set by hand. Changes
  over time that no covariate explains, such as a region's decline after a campaign, are therefore missed.
- **The region multipliers are a fitted residual.** They absorb everything the covariates miss and are not
  transferable: a multiplier fitted for 2022-2024 says nothing about another period, and nothing about the
  cells inside a region, which all share it.
- **The urban effect comes out stronger than it was set.** With `urban_habitat_factor` 0.1 (a tenth of the
  rural EIR), Senegal's urban centres simulate about 0.1% prevalence against 3.3% rural, a far wider gap than
  the three- to fivefold one surveys report, because transmission there sits near the threshold where it dies
  out. Check this before using the model's urban numbers.
- **One vector, one parasite.** No species mix, no insecticide or drug resistance, no P. vivax.
- **Thermal curves are approximate.** The constants in `priors/climate.yaml` must be checked against the
  published fits before research use, and `heat_tolerance` is a crude stand-in for species and microclimate.

## Web app

A React front end in `web/` for setting priors and looking at what they simulate. It edits every prior (fixed,
a distribution, or varying between facilities, with a histogram of draws), loads `examples/*.yaml` as presets,
imports and exports prior overrides as YAML, and plots several worlds drawn from the priors: the total over
facilities per world, the spread between facilities, a map, one facility's cases, prevalence, EIR and climate, and
the parameter values each world drew. Covariates are generated with `scripts/make_covariates.py`.

```console
uv run --group web uvicorn malaria_sim.server:app --port 8000   # the API, in the repository root
cd web && npm install && npm run dev                             # the front end, at http://localhost:5173
```

Or `npm run build` once in `web/`, and the API serves the built app at http://localhost:8000.

## Development

```console
uv run pytest
```

## License

AGPL-3.0. See `LICENSE`.
