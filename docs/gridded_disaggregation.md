# Gridded malaria disaggregation: status and model survey

Status note for the work on estimating gridded transmission parameters from aggregated health
data, written 2026-12-20. Covers what is built, what the data supports, and what the literature
offers for the inference step that is still open.

## The goal

Train a model that takes **weekly case counts reported by health facilities** and returns a
**gridded estimate of malaria transmission suitability** underneath them: per cell and week,
vectorial capacity (climate and habitat potential) and EIR (infectious bites per person).

The route chosen is simulation-based and amortised:

1. simulate malaria on a daily grid with a mechanistic model (`malaria_sim.grid`);
2. aggregate the simulated cases to facilities and weeks, adding reporting and noise;
3. train a network on many simulated worlds to map the weekly facility series plus the gridded
   climate and population back to the per-cell suitability that produced them;
4. apply the trained network to the real Senegal data.

Step 3 is where the open modelling questions are, and the survey below is about that step.

## Where the code stands

Branch `feat/malaria-grid` in `malaria-sim`, uncommitted, 57 tests passing.

| Piece | State |
| --- | --- |
| `space.Grid` | Locations as pieces of a regular grid's squares. Smooth parameter fields and travel weights by FFT over the squares, so no distance matrix over thousands of cells. |
| `Context.grid`, `spatial_field` | Optional grid on the context; smooth draws route through it, falling back to the Cholesky method for facilities. |
| `modules/dynamics` | Travel goes through `Grid.spreader` on a grid and the dense matrix otherwise; a `national_travel` term was added alongside. |
| `malaria_sim.grid` | Runs climate, interventions and dynamics per cell, one step a day, and returns daily `prevalence`, `incidence`, `clinical_incidence` and `eir` as (time, y, x) rasters. |
| `malaria_sim.rasters` | Puts rainfall, temperature and population on one grid; reads Icechunk, Zarr and netCDF; classifies cells by degree of urbanisation. |
| `grid_priors.yaml` | Grid defaults: variation between cells is spatially smooth only, plus urban and peri-urban habitat factors. |
| `scripts/` | `simulate_grid`, `calibrate_grid` (habitat multiplier per region plus global parameters), `validate_grid` (simulated vs reported by region and month), `export_ogs` (view a simulation on the geoservice map), `plot_grid`. |

**The gap that matters for this report.** `grid.py` deliberately has no reporting stage: it
returns the true state of every cell. The step that turns a simulated world into a *training pair*
— cells summed to facility catchments and weeks, then passed through `reporting` and `noise` — is
not written. Neither is the cell-to-facility mapping (catchments, and facilities without
coordinates sharing their parent's area). Everything in the survey below assumes that aggregation
operator exists and is differentiable or at least cheap.

## The data

**Senegal** (`~/Data/CH/ogs-senegal`), the target dataset:

- rainfall, CHIRPS v3, 0.05 deg, 127 x 93 squares, daily 2022-01-01 to 2026-09-30;
- mean temperature, ERA5-Land, 0.1 deg, 64 x 47 squares, same days;
- population, WorldPop 2024, 1 km, 18.3 million people;
- health data: 1,799 facilities reporting weekly, 2022-W01 to 2026-W36, 244 weeks, no missing
  weeks, grouped into 79 parent units; 1,243 facilities have point coordinates, 556 do not, and
  one coordinate is invalid (latitude 9981).

Both climate sources exist twice: as monthly netCDF in `cache/`, and as published Icechunk stores
the geoservice map viewer reads.

**Scale of the problem.** About 6,500 squares at 0.05 deg over Senegal, roughly 10,000 cells once
cut by catchment. Two output channels per cell per week over 244 weeks is of order 5 million
numbers to estimate from 1,799 x 244, about 440,000 observed counts. The problem is
underdetermined by roughly an order of magnitude. What makes it tractable is not the data volume
but the structure imposed on it: the mechanistic model, the smooth priors, and the climate rasters
that carry most of the week-to-week signal. That is worth stating plainly before any architecture
is chosen, because it decides what the network can honestly claim to recover.

## Model families in the literature

Searches covered disaggregation regression, aggregated-output GPs, point-process catchment models,
amortised simulation-based inference, and deep disaggregation. Five families emerged. All of the
summaries below come from abstracts and search snippets, not from reading the papers in full.

### 1. Disaggregation regression

The Malaria Atlas Project line of work, packaged as the R package `disaggregation` and fitted with
TMB. A pixel-level rate is a covariate effect plus a Gaussian process for the spatial structure the
covariates miss; pixel values are summed, population-weighted, to match the observed polygon
counts. Normal and binomial likelihoods are both supported. Lucas and colleagues extend it with
prevalence survey points, either as a covariate built from a GP fitted to the surveys or in a joint
model; they report the simpler version generally beats the baseline while the joint model is
mixed. A related paper swaps the GP for an artificial neural network, leaning on the wide-hidden-
layer limit in which a single-layer network approximates a GP.

*Fit to this project.* Mature, well tested, and the obvious baseline. But it is statistical rather
than mechanistic, typically annual, and carries no transmission dynamics, so it cannot return the
quantities wanted here. Worth building as a yardstick, not as the model.

### 2. Aggregated-output Gaussian processes

Law, Sejdinovic and colleagues (NeurIPS 2018) learn pixel-level intensities directly from
aggregated counts: a GP models the intensity, aggregation breaks the standard evidence lower
bound, and they derive new bounds that work for several likelihoods including Poisson counts. They
demonstrate it on malaria incidence with over a million observations. Nearby work includes
deconditional downscaling with GPs, which frames the problem as deconditioning and introduces
conditional mean processes, and aggregated multi-output GPs, which handle several granularities at
once and note the problem's other names: statistical downscaling, spatial disaggregation, areal
interpolation.

*Fit.* The cleanest statement of the aggregation problem in ML terms, and the variational bounds
are reusable. Still a latent-intensity model, not a mechanistic one.

### 3. Aggregated log-Gaussian Cox processes with a catchment sub-model

The closest published analogue to the Senegal setting, because these use routine facility data
rather than surveys, and monthly rather than annual.

- **Zambia:** monthly incidence as an aggregated LGCP over a latent continuous surface of case
  locations, with aggregation handled by data augmentation, facility catchments modelled from
  treatment-seeking behaviour, and explicit handling of differing treatment-seeking rates,
  inconsistent reporting and overlapping catchments.
- **Haiti:** a hierarchical Bayesian model linking a latent pixel-level incidence surface with
  spatio-temporal components to facility case data through a catchment sub-model, producing 1 km
  endemicity maps and seasonality profiles.
- **Namibia:** monthly fine-resolution incidence with treatment-seeking probability declining with
  distance from the facility, remotely sensed spatio-temporal covariates, and uncertainty carried
  through.
- **Senegal (2025 preprint):** facility-level incidence with overlapping catchment populations, a
  Bayesian hierarchical model via INLA-SPDE on fine environmental covariates, then dasymetric
  disaggregation to 1 km. Notes that higher incidence appears near facilities, which likely means
  under-diagnosis in remote areas.

*Fit.* This family has already solved the operational problems that will bite here — unknown and
overlapping catchments, care-seeking bias, uneven reporting — and the Senegal preprint is on the
same country and data type, so it is the natural comparison. It models a smooth latent risk
surface rather than mechanism, so it answers a different question, but its catchment sub-model is
worth copying rather than reinventing. The distance-decay treatment-seeking idea in particular is
a better answer to the 556 facilities without coordinates than fixed weights on a parent's area.

### 4. Amortised simulation-based inference

The family the chosen approach belongs to.

- **Neural Bayes estimators** (Sainsbury-Dale, Zammit-Mangion and co-authors): networks trained to
  approximate Bayes estimators, making inference likelihood-free and fast. Permutation-invariant
  architectures handle replicated spatial fields; a graph-neural-network version removes the
  earlier restriction to gridded data; a later paper extends to incomplete data by Monte Carlo EM.
  Implemented in the `NeuralEstimators` package (Julia and R).
- **Neural posterior estimation for epidemics:** NPE applied to a stochastic susceptible-infected
  model of hospital infections gives accurate posteriors with greater sample efficiency than ABC,
  and recovers location-based heterogeneity in transmission risk. Related work covers spatial
  individual-level models and final-outcome data.
- **The caveat, stated by the NPE authors themselves:** neural SBI methods can give unreliable
  inferences under model misspecification. For this project that is the central risk, since the
  simulator will certainly be wrong in ways the real Senegal data is not.

*Fit.* Directly applicable, and the right place to borrow architecture and training protocol from
rather than inventing one. Two things to take: permutation invariance over reporting units, so the
network does not depend on facility ordering, and the papers' validation protocol for checking
that an amortised estimator is calibrated and not just confident.

### 5. VAE-encoded priors: aggVAE

Semenova, Mishra, Bhatt, Flaxman and Unwin map malaria prevalence in Kenya across the 2010 boundary
change. GP prior realisations are drawn on a fine grid, aggregated to administrative units, and the
aggregated draws encoded with the PriorVAE technique; the trained decoder, aggVAE, then serves as
the prior during MCMC. They report inference orders of magnitude faster than combining the original
GP prior with the aggregation step each iteration. Implemented in NumPyro and JAX, code public at
`MLGlobalHealth/aggVAE`.

*Fit.* The most directly transferable piece of machinery found. It is NumPyro and JAX, as
malaria-sim is; it attacks exactly the expensive part of this problem, drawing a smooth field on a
fine grid and aggregating it to units; and it offers a route to full posterior uncertainty rather
than point estimates. If calibrated uncertainty on the suitability maps turns out to matter more
than speed at inference time, this is the alternative to the amortised network, and the two are not
exclusive: a VAE-encoded prior could sit inside the simulator as the way cell-level variation is
drawn.

### 6. Deep disaggregation and learning from label proportions

Architectural ideas rather than a modelling framework. SARN, a structurally-aware recurrent network
with spatial attention for spatio-temporal disaggregation of urban data; learning from label
proportions applied to satellite imagery, where losses use only aggregated proportions and fine
labels are reserved for evaluation; CNNs trained to output pixel density maps from aggregated
totals alone; POMELO for population downscaling. The LLP literature traces back to Quadrianto and
colleagues' count variant.

*Fit.* Useful for one specific question: how to make the network's predictions respect the observed
totals. Options are a soft penalty in the loss, a hard projection after the network, or dasymetric
rescaling at inference. The LLP evaluation convention is also worth copying, holding fine-grained
truth out of training and using it only to score.

## What this suggests

**The chosen approach is defensible and distinctive.** No paper found does what is planned here:
train an amortised network on a mechanistic grid simulator to recover transmission parameters from
routine weekly facility data. The published work is either statistical disaggregation of a latent
risk surface (families 1-3) or amortised inference on far simpler models (family 4). The advantage
is real: the output is interpretable mechanistically and can be pushed forward in time, which a
smooth risk surface cannot.

**The risks are equally real**, and two deserve naming.

1. *Misspecification.* The amortised network learns the simulator's inverse, not reality's. If the
   simulator's seasonality, care-seeking or intervention history is wrong, the network will return
   confident and wrong suitability maps for Senegal. The NPE literature flags this explicitly.
2. *Identifiability.* As noted above, the problem is underdetermined by an order of magnitude, so
   what the network recovers is mostly determined by the priors and the climate rasters. It needs
   demonstrating, not assuming.

**Both point to the same first experiment**, before any real data is touched: simulate worlds where
the per-cell suitability is known, train on some, and test whether the network recovers the truth
on held-out worlds. If it cannot recover known suitability from data generated by the very
simulator it was trained on, nothing downstream is worth doing. This is cheap, it is the standard
validation in the neural Bayes estimator papers, and it directly measures the identifiability
question.

**A baseline is worth the effort.** Disaggregation regression (family 1) or the Senegal INLA-SPDE
approach (family 3) on the same facility data gives a published yardstick. If the mechanistic route
does not beat it on whatever is observable — held-out facilities, held-out weeks, or prevalence
survey points if any exist for Senegal — that is important to know early.

## Open questions

- **Catchments.** Fixed Voronoi catchments, or distance-decay treatment seeking as in the Zambia
  and Namibia work? The latter is better founded and handles overlap, but adds parameters.
- **Facilities without coordinates.** 556 of 1,799. Sharing a parent's area by fixed weights was
  the earlier decision; a care-seeking model would handle them more naturally.
- **Reporting.** The Senegal preprint's observation that incidence appears higher near facilities
  suggests distance-dependent under-diagnosis that the reporting module does not currently model.
- **Target definition.** Vectorial capacity and EIR were chosen. Vectorial capacity needs a mean
  adult mosquito density output from `dynamics`, which does not exist yet.
- **Uncertainty.** Point estimates from an amortised network, or a posterior via aggVAE-style
  priors? Decide before the architecture is fixed.

## Next steps

1. Write the aggregation operator: cells to facility catchments to weeks, then `reporting` and
   `noise`. This is the missing piece for training pairs.
2. Build the Senegal cells: 0.05 deg squares cut by catchment, WorldPop weights, daily weather from
   the cache.
3. Run the recovery experiment on simulated worlds before touching real data.
4. Build a disaggregation-regression baseline for comparison.
5. Read in full, at least: the Zambia LGCP paper, the aggVAE paper and code, and the Senegal 2025
   preprint.

## Caveats

Everything in the survey comes from search result summaries and abstracts, not from reading the
papers. Author lists, dates and numerical claims should be checked against the sources before any
of this is cited. Several arXiv identifiers returned by the search could not be verified and one
was flagged as doubtful by the search tool itself.

## Sources

- disaggregation R package: <https://arxiv.org/pdf/2001.04847>
- Neural networks and disaggregation regression: <https://arxiv.org/pdf/2304.08419>
- Prevalence surveys in disaggregation models:
  <https://medrxiv.org/content/10.1101/2020.02.14.20023069v1.full.txt>
- Variational learning on aggregate outputs with GPs: <https://arxiv.org/pdf/1805.08463>
- Aggregated multi-output GPs across domains: <https://ar5iv.arxiv.org/html/2206.12141>
- Malaria risk mapping from routine data, Zambia: <https://arxiv.org/abs/2106.14436>
- Fine-scale incidence mapping, Senegal 2025 preprint:
  <https://www.preprints.org/manuscript/202506.0590/v1>
- Haiti endemicity mapping: <https://elifesciences.org/articles/62122.pdf>
- Likelihood-free estimation with neural Bayes estimators: <https://arxiv.org/pdf/2208.12942v3>
- Neural Bayes estimators for irregular spatial data: <https://arxiv.org/html/2310.02600v3>
- Neural Bayes estimators with incomplete data: <https://arxiv.org/pdf/2501.04330v2>
- Neural posterior estimation for stochastic epidemic modelling: <https://arxiv.org/pdf/2412.12967>
- aggVAE, Kenya: <https://arxiv.org/abs/2305.19779v3>, code
  <https://github.com/MLGlobalHealth/aggVAE>
- SARN, spatio-temporal disaggregation: <https://arxiv.org/pdf/2306.07292>
- Learning from label proportions, satellite imagery: <https://arxiv.org/pdf/2306.12461>
