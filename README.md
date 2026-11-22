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
| `interventions` | calendar → multipliers on biting, mosquito mortality and infection | Bed net campaigns with decaying coverage, and seasonal malaria chemoprevention |
| `dynamics` | the above, population → `incidence`, `clinical_incidence`, `prevalence`, `eir` | Larvae with density dependence; adult mosquitoes susceptible, incubating (three stages) and infectious; people susceptible, in the liver stage, clinical (treated or not), asymptomatic and clinically immune, with waning immunity, imported infections, births and deaths |
| `reporting` | incidence → `expected_reported`, `is_reported` | Case confirmation and its trend, test-kit stockouts, completeness, reporting outages and facilities that start late |
| `noise` | expected reported → `cases` | Negative binomial counts and data-entry outliers |

`malaria_sim/space.py` provides the spatial structure: parameters that vary between facilities can have a
spatially smooth part, drawn from a Gaussian process over the facilities' distances.

`incidence` is the clinical cases treated at the facility, the cases it can report. Because immunity builds up
with exposure, clinical incidence levels off as transmission rises, while prevalence and the entomological
inoculation rate (`eir`) keep rising; below a threshold of mosquito density, local transmission dies out and only
imported cases remain. Seasonality is strongest at moderate transmission.

Modules pass named arrays to each other and nothing else, so a module can be replaced by another with the same
inputs and outputs: pass a different `pipeline` to `malaria_sim.simulate_dataset`. A P. vivax model with relapses
from the liver, for example, would replace `dynamics`.

The thermal curve parameters in `priors/climate.yaml` are approximate and must be checked against the published
fits (Mordecai et al. 2013, Ecology Letters 16:22-30) before the simulator is used for research. The default
`larval_capacity` is calibrated to give about 20 infectious bites per person a year with the covariates from
`scripts/make_covariates.py`.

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

## Development

```console
uv run pytest
```

## License

AGPL-3.0. See `LICENSE`.
