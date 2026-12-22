# Explaining Kédougou: what the literature says, and what data could replace the fitted residual

The Senegal grid model reproduces every region's case rate, but it does so for Kédougou by giving that region a
fitted habitat multiplier of **16.8** — six times any other wet region. The counterfactual (LOG.md §12) shows the
burden is almost entirely that number, not the climate:

| Kédougou's multiplier | treated/1000/yr | mean prevalence |
|---|---|---|
| 16.8 (as fitted) | 331.8 | 60.8% |
| 2.9 (Kolda's) | 24.3 | 1.8% |
| 1.0 (none) | 0.8 | 0.0% |

So the multiplier is a placeholder for a real driver the covariates lack. This note collects what is known about
that driver and which datasets could stand in for it.

## 1. What the literature says

### The burden is real, and it is an outlier

Reported incidence in Kédougou was about **300 per 1,000 in 2016** and **429 in 2017**, against a national
average below 25 and most regions below 10 ([Diouf et al. 2020](https://arxiv.org/pdf/2004.06482);
[forecasting study, 2025](https://link.springer.com/article/10.1186/s44398-025-00007-4)). In 2010 the region
already had the country's highest all-cause child mortality and parasite prevalence. This is a long-standing
pattern, not a recent surveillance artefact or a one-year spike.

### Climate sets the timing, not the level

Kédougou is Sudano-Guinean: over 1,000 mm of rain, a season from May to November, relatively high humidity.
Cases rise sharply just after the rains start. But climate cannot explain the *contrast* with its neighbours —
Ziguinchor gets more rain (1,560 vs 1,161 mm/yr) and more simulated larval habitat, and reports a twentieth of
the cases. Rainfall explains *when* Kédougou's season runs, which the model already captures well
(monthly r ≈ 0.88), and not *why its level is twenty times higher*.

### Artisanal gold mining

The most-cited explanation. Gold mining is a main livelihood in the region, and miners are a formally recognised
high-risk group in Senegal's national strategy ([PATH](https://www.path.org/our-impact/articles/high-risk-groups-in-senegal/)).
The mechanisms suggested are:

- **Migrant influx** from Mali and Guinea into mining settlements — people arriving with little acquired immunity,
  and a population that WorldPop's residential counts will not see.
- **No net use.** Formative research found LLIN use is not routine among miners; they reported being uncomfortable
  under nets, probably because of the heat.
- **Mining pits** hold standing water, creating breeding sites that no rainfall-driven habitat term predicts.

A 2025 controlled study in Saraya district found that a tailored intervention package produced **no difference in
malaria prevalence or net use among gold miners**, while the same package worked for Koranic school students.
The authors attributed the null result to high population turnover
([PLOS Global Public Health](https://journals.plos.org/globalpublichealth/article?id=10.1371%2Fjournal.pgph.0004569)).
So mining is both a plausible driver and a hard one to intervene on — and turnover is itself a modelling problem,
since it means the at-risk population is not the resident population.

### Mobility and the borders

The region borders Mali and Guinea. Diouf et al. built a malaria control model specifically to explain Kédougou
using **mobility data**, which is a direct statement that residents-and-climate models like ours do not suffice.
Our model has a `national_travel` term fitted at 0.013 — a single global number, with no cross-border component
at all.

### Two caveats on the model's own assumptions

- **Non-falciparum infections.** *P. vivax* has been documented in Kédougou
  ([Niang et al. 2015](https://link.springer.com/article/10.1186/s12936-015-0808-y)). Our model is single-species
  *P. falciparum*. Vivax relapses from liver-stage hypnozoites would produce exactly the pattern the multiplier is
  being used to reproduce: cases that never fall to zero in the dry season.
- **Surveillance intensity.** Senegal rolled out proactive community case management in high-burden areas
  ([PCCM case study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7183580/)). Actively seeking cases in the southeast
  raises *reported* incidence without raising transmission. Our `treatment_seeking` is one global constant, so any
  regional difference in detection lands in the habitat multiplier.

## 2. Data sources

### Tier A — already in the OGS instance

These are built-in data sources in `open-climate-service`, so adding one is a template plus an ingest, and
`rasters.load(static=...)` already accepts extra covariates. Lowest friction by far.

| Source id | Res. | Why it might matter |
|---|---|---|
| `era5land_soil_moisture_daily` | 9 km | The physical version of our hand-rolled water memory (fitted half-saturation 120 mm, memory 4.9 d). Likely a better habitat driver than rainfall alone. |
| `copdem30_elevation_static` | 30 m | Slope controls where water pools and stays. Kédougou is the one hilly region — this is the obvious first test for the dry-season floor. |
| `modis_ndvi_monthly` / `modis_evi_monthly` | 250 m | Standard malaria covariates; greenness tracks moisture availability at a finer scale than ERA5-Land. |
| `esacci_landcover_fraction_yearly` | 1 km | Wetland, cropland and forest fractions; a proxy for breeding habitat type. |
| `modis_flood_daily` | 250 m | Observed standing water. |
| `glofas_river_discharge_daily` | 5 km | Permanent streams — Kédougou holds the Gambia river headwaters. |
| `worldpop_agesex_global2_100m` | 100 m | Under-5 share. The model has no age structure, yet reported cases are age-skewed. |
| `era5land_dewpoint_daily` | 9 km | Humidity drives adult mosquito survival, which our Martens term handles with temperature only. |

### Tier B — open, external, needs fetching

| Dataset | What it gives | Access |
|---|---|---|
| **MAP PfPR 2–10** | Survey-based parasite rate, independent of care-seeking. **The key validation target.** | [`malariaAtlas` R package](https://github.com/malaria-atlas-project/malariaAtlas) `getRaster()`; e.g. `Malaria__202206_Global_Pf_Parasite_Rate` |
| **MAP ITN access & use** | 1 km, yearly 2000–2020, 40 countries ([Bertozzi-Villa et al. 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8196080/)) | same package / MAP layer catalogue |
| **MAP travel time to healthcare** | Care-seeking proxy; our `treatment_seeking` is global | MAP "Accessibility" theme |
| **Housing quality** (Tusting et al. 2019, *Nature*) | Improved-housing prevalence; effect on malaria comparable in strength to ITN use | [map.ox.ac.uk housing project](https://map.ox.ac.uk/research-project/housing_in_africa/) |
| **JRC Global Surface Water** | 30 m, **seasonality band = months of water per year**: the physical version of `permanent_habitat`, which we fit as one global number (0.0045) | Google Earth Engine `JRC/GSW1_4/GlobalSurfaceWater` |
| **DHS / MIS Senegal** | Continuous surveys: regional parasite prevalence and net coverage. Independent of our case data | dhsprogram.com, free registration and a download request |

### Tier C — plausible but hard to get

- **Artisanal mining site locations.** No ready open download for Senegal confirmed. The 2020 Sentinel-2 mapping
  study sourced sites from Senegal's **Direction des Mines et de la Géologie** database, which does not appear to be
  publicly downloadable ([Ngom et al. 2020, *GeoHealth*](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2020GH000310)).
  Two satellite-derived candidates exist — Couttenier et al.'s deep-learning map of 13 West African countries, and
  [SmallMinesDS](https://www.researchgate.net/publication/391411842_SmallMinesDS_A_Multi-Modal_Dataset_for_Mapping_Artisanal_and_Small-Scale_Gold_Mines) —
  but **Senegal coverage is unconfirmed for both**. Worth ten minutes checking before anything else here.
- **Mobile-phone mobility**, as used by Diouf et al. Not open.
- **Mining camp populations and turnover rates.** No source found.

## 3. Result: validated against MAP PfPR 2-10 (2026-12-20)

Done, with `scripts/compare_map.py`. The answer is not the clean yes/no the test was designed for, and it is more
useful than either.

| measure | Kédougou | median region | ratio |
|---|---|---|---|
| reported cases /1000/yr | 300.8 | 6.9 | **43.8x** |
| simulation, PfPR 2-10 | 56.3% | 0.51% | **110.5x** |
| MAP PfPR 2-10 | 3.0% | 1.95% | **1.6x** |

**MAP cannot arbitrate this.** Its credible intervals span 3.5-8.2 percentage points per region while its regional
means span 1.8 — no information to separate them. Its own north/south ratio is 2.3x where the 2014 continuous DHS
found 0.1% against 5.9% in under-5s. The Senegal surface is over-smoothed and under-informed by surveys.

**It does set a ceiling, and our model is over it.** The simulation falls outside MAP's credible interval in 9 of
14 regions — too high across the southeast, too low across the dry north. MAP's highest single cell anywhere in
Senegal is 30.9% against our region-wide 56.3%, and
[school surveys in Kédougou in November 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11936201/) found
4.2%-27.0% by school. The model is roughly **2-13x too high** there.

**So the multiplier is not purely a habitat problem.** `treatment_seeking` is a single global constant, so the
model cannot express "this region detects a larger share of its infections". To reproduce 300 reported cases per
1,000 it has no choice but to raise prevalence to holoendemic levels nothing else supports. Part of Kédougou's
excess is therefore likely **detection rather than transmission** — which is what proactive community case
management in the southeast would do. That part of the fix belongs in the reporting module.

This reorders the list below: a regional reporting term now ranks with the habitat covariates, and **DHS/MIS
regional parasite prevalence** becomes the priority, being survey-based at region level and able to settle what
MAP cannot.

## 4. Result: the detection hypothesis survives (2026-12-20)

`modules/reporting.py` runs in the grid pipeline unchanged — `grid.run()` already takes a `pipeline` argument —
and with its artefact rates zeroed it reduces exactly to `expected_reported = incidence x confirmation_rate`, for
+0.5 GB and no extra time at full scale. `confirmation_rate` is the right lever because it is a pure observation
multiplier: unlike `treatment_seeking`, which cuts a case's infectious period from 15 days to 5 and so feeds back
on transmission, it moves recorded cases without moving prevalence.

Bounding experiment, lowering Kédougou's habitat multiplier and reading off how far its treated cases fall:

| Kédougou PfPR 2-10 | habitat multiplier | detection vs rest | rest records at most |
|---|---|---|---|
| 55.9% (current fit) | 16.80 | 1.0x | 100% |
| 27.0% (highest school, 2021) | 5.05 | 1.5x | 67% |
| 15.0% (mid school range) | 3.85 | 2.1x | 48% |
| 4.2% (lowest school, 2021) | 3.19 | 5.3x | 19% |

**The 16.8 anomaly dissolves.** Anywhere in the survey-plausible range the multiplier lands at 3.2-5.0 — inside
the range every other region already has — and the detection advantage needed is only 1.5-5.3x. Proactive
community case management is a sufficient explanation; no exotic driver is required, and the gold-mining and
mobility covariates are no longer needed to rescue the fit (they may still improve it).

**But the model is barely constrained here.** Between multipliers 2.18 and 3.86, prevalence runs from 0.11% to
15.2%: a 1.8x change in carrying capacity moves prevalence 140-fold, across the transmission threshold. Case
counts alone cannot pin the multiplier, so a modest error in the prevalence target becomes a large error in it.
That makes a real regional prevalence series the priority over any further tuning.

## 5. The DHS series, and how to get it (2026-12-20)

`scripts/fetch_dhs.py`. There are two tiers, and the quick one needed no account:

**Tier 1 - the indicator API, open.** `https://api.dhsprogram.com/rest/dhs/data?...&breakdown=subnational`
serves aggregated indicators with no registration and no key. For Senegal the latest survey carrying a
subnational malaria breakdown is SN2017DHS; saved to `~/Data/CH/dhs_SEN_admin1_malaria.csv`. Use
`ML_PMAL_C_RDT` (RDT) or `ML_PMAL_C_MSY` (microscopy), never mixed: microscopy is less sensitive and reads
systematically lower. DHS tests children 6-59 months, so convert before comparing with anything PfPR 2-10.

**Tier 2 - microdata, needs an approved account.** Register at dhsprogram.com, create a project describing the
research and the countries wanted; approval is usually a day or two. Malaria results live in the PR
(household member) recode: `HML32` microscopy, `HML35` RDT, with `HV001` the cluster. GPS coordinates are a
separate request with its own justification, and **cluster coordinates are deliberately displaced** - up to 2 km
urban, 5 km rural, 1% of rural up to 10 km. At our 0.05 degree (~5 km) cells that displacement is the size of a
cell, so fit at region level and treat cluster-level work as a separate exercise.

**Newer than 2017:** only in the report PDFs, not the API - SN2020MIS (MIS38.pdf, 5.5 MB) and SN2023DHS
(FR390.pdf, 11.1 MB). The 2020-21 MIS is the better target: it is a malaria survey, and closer to our window.

### What it showed

| region | DHS 2017 RDT 6-59mo | as PfPR 2-10 | model 2022-24 |
|---|---|---|---|
| Kédougou | 15.3% | 16.7% | 55.9% |
| Tambacounda | 4.8% | 5.3% | 7.2% |
| Kolda | 2.9% | 3.2% | 7.9% |
| most others | 0.0-0.2% | 0.0-0.2% | 0.1-0.6% |

MAP is unusable here - it put Kédougou at 3.0% and Louga at 3.4% against measured 15.3% and 0.0%. The model's
*contrast* is about right (110x top-to-median against 76x, same ranking); its *level* in the southeast is about
3x too high. At PfPR 17%, section 4's table gives a habitat multiplier near 4.0 and a detection advantage near
1.9x. So Kédougou is **both** genuinely high-transmission **and** probably better surveilled - not one or the
other, and no exotic driver is needed for either part.

### The 2020-21 MIS

`~/Data/CH/dhs-reports/MIS38.pdf`, Table 4.6. It tested for malaria in **only three regions** - Tambacounda,
Kolda and Kédougou - so there is no newer national regional series than 2017. Those three are where the model
overshoots, so it still answers the question.

| region | DHS 2017 | MIS 2020-21 | as PfPR 2-10 | model | model / survey |
|---|---|---|---|---|---|
| Kédougou | 15.3% (n=631) | 9.3% (n=53) | 10.2-16.7% | 55.9% | **4.2x** |
| Kolda | 2.9% (n=801) | 5.5% (n=248) | 3.2-6.0% | 7.9% | 1.7x |
| Tambacounda | 4.8% (n=917) | 4.2% (n=233) | 4.6-5.3% | 7.2% | 1.5x |

The overshoot is **concentrated in Kédougou**; Kolda and Tambacounda sit within 1.5-1.7x, which for a simulator
is a plausible world rather than a defect. At PfPR 13%, section 4's table gives a multiplier near 3.7 and a
detection advantage near 2.3x.

**Saraya, the gold-mining district, is the hot spot inside Kédougou**: 17.5%, against 2.6% in Kédougou town and
4.7% in Salemata - the direction the mining literature predicts. But n = 23, 24 and 6, and the Wilson intervals
(7.0-37.3% against 0.3-18.0%) overlap. Suggestive, not evidence. What it does settle is the unit of analysis:
**test a mining covariate against districts, not regions** - the signal is invisible once Kédougou is averaged.

## 6. What to try, in order

**One caution first, because it cuts the wrong way.** Adding travel time to healthcare will *not* close the gap —
it widens it. Observed cases ≈ transmission × care-seeking. If Kédougou's true care-seeking is lower than the
global fitted value, the model needs *more* transmission to match the same reported cases, so the multiplier grows.
It is still worth adding for realism, but it is not the explanation.

1. **Validate against MAP PfPR 2–10 first.** This is the cheapest and most decisive step, and it does not require
   changing the model at all. PfPR comes from surveys, so it is independent of how hard anyone looks for cases.
   If Kédougou is also an outlier in PfPR, the excess transmission is real and we keep hunting covariates. If it is
   not, then a good part of that 16.8 is **surveillance intensity**, and the fix belongs in the reporting module,
   not the habitat term. Note that the model's `prevalence` is all-age, so convert before comparing
   (Smith et al. 2007, *Malar J* 6:131) — the grid docstring already flags this.
2. **ITN use (MAP).** Points the right way: miners don't use nets, so low coverage means more transmission. Our
   `itn_coverage` is currently a single fitted number for the whole country.
3. **Surface water permanence (JRC) + slope (CopDEM).** Aimed squarely at the year-round floor — dry-season
   prevalence stays at 35.7% in Kédougou while every other region drops to 0.1–0.5%. If hill streams hold water
   through the dry season, this is the mechanism, and `permanent_habitat` should stop being a global constant.
4. **Mining sites**, if a usable layer exists. Would carry both the breeding-site and the migrant-population effect.
5. **Soil moisture, NDVI, land cover** to improve the habitat term generally — a better model everywhere, but
   unlikely on its own to produce a 6× regional contrast.

**The success criterion is concrete:** re-fit with a new covariate and watch Kédougou's multiplier. If it falls
toward the other regions' 1.7–4.5 while the fit elsewhere holds, the covariate is carrying the signal the residual
was standing in for. If it stays near 16.8, that covariate is not the answer.

Until one of these lands, treat the 16.8 as "everything we cannot explain": do not transfer it to another period,
another country, or a forecast. It is exactly the number that stops being right when a mining camp moves or a
campaign arrives.

## 7. Result: the covariate habitat model (2026-12-21)

The fitted per-region `habitat_multiplier` is replaced by a log-linear model of gridded covariates with one
**global** coefficient each, so the regional pattern is predicted rather than fitted region by region. Twelve
layers were taken from MAP over WCS, clipped to Senegal (`scripts/fetch_covariates.py`, 11.1 MB), and put on
the simulation grid as population-weighted z-scores (`scripts/build_covariates.py`).

### What had signal, before any fitting

Population-weighted regional means against reported cases and DHS 2017 prevalence (Spearman):

| layer | vs log cases | vs DHS | verdict |
|---|---|---|---|
| *An. gambiae* suitability | **0.78** | **0.72** | the one that works |
| *An. arabiensis* | 0.75 | 0.72 | near-constant except the far north; a disguised Saint-Louis dummy |
| IRS coverage | 0.72 | 0.46 | constant 0.051 everywhere: no information |
| housing quality | -0.33 | **-0.46** | right sign and mechanism, but collinear with the urban term |
| ITN use / access | -0.18 | -0.26 | matches the DHS regional numbers; a weak lever |
| *An. melas* | -0.02 | -0.02 | **the mangrove hypothesis is dead** |
| effective treatment | 0.23 | 0.04 | constant 0.385 everywhere |

**The *An. melas* hypothesis was wrong.** The idea was that the wet Casamance reports few cases because its
mangrove and tidal creeks breed the brackish-water *An. melas*, a poor vector, instead of *An. gambiae* s.s.
MAP's *melas* surface is 0.89-0.99 nearly everywhere in Senegal, so it separates nothing. The Casamance
*is* separated, but by *gambiae* being low there (0.27-0.28) rather than by *melas* being high.

### The fit, with no free per-region parameter

`calibrate_grid.py --covariates ... --inner-steps 0 --final-steps 0` holds every multiplier at 1 and fits the
coefficients with the globals, on the simulation grid (600 evaluations, 3.4 s each).

| | observed | run5 (14 free regional numbers) | covariate model (0) |
|---|---|---|---|
| Spearman vs reported cases | - | ~1.0 by construction | **0.73** |
| Spearman vs DHS prevalence | - | - | **0.74** |
| top/median contrast | 42.3x | 42.3x by construction | **44.5x** |
| rms log10 error on the rate | - | ~0 by construction | 0.28 (a factor of 1.9) |

**The inversion is fixed.** The climate-only model put Casamance above the southeast; the covariate model puts
Ziguinchor at 5.9 and Sédhiou at 7.6 against 8.5 and 8.1 observed, and Kédougou at 263 against 331.

### One covariate is enough

Refitting with *gambiae* alone (`output/grid_senegal/cov3`, 9 parameters instead of 12) gives Spearman 0.71
against cases and 0.73 against DHS, contrast 44.2x, rms log10 0.29 -- indistinguishable from the four-covariate
fit. **A single global coefficient replaces fourteen fitted regional numbers.**

### Which covariate does the work

Dropping one coefficient at a time from the fit:

| dropped | loss | rho cases | rho DHS | Kédougou |
|---|---|---|---|---|
| (none) | 0.649 | 0.727 | 0.737 | 263 |
| *gambiae* | **8.065** | 0.692 | 0.553 | **0.7** |
| *arabiensis* | 1.297 | 0.749 | 0.726 | 162 |
| *funestus* | 0.666 | 0.714 | 0.737 | 239 |
| *melas* | 0.681 | 0.745 | 0.749 | 254 |

*gambiae* carries the model: without it Kédougou collapses to 0.7 per 1,000 and the country empties. The other
three barely move the loss and each *improves* the rank correlation when dropped, which is overfitting.

### What is still wrong

- **A floor of ~5.4 per 1,000** in every low region, against 1.6-4.4 observed, and it is **domestic travel,
  not importation**. Zeroing `national_travel` drops Saint-Louis from 5.44 to 0.054; zeroing
  `imported_per_1000_per_year` moves it to 5.38, which is nothing. Every quiet region is being seeded by
  infections carried out of the southeast. `national_travel` is one global rate applied without distance, so
  Saint-Louis receives the same per-head seeding as Kolda despite being 700 km from Kédougou. Making it
  distance-weighted is the clearest next gain: it is the single term setting the error in nine of fourteen
  regions.
- **Kaolack 11.4 against 36.8, Diourbel 5.8 against 29.5.** The groundnut basin is under-predicted; *gambiae*
  does not mark it out.
- **Three parameters sit on a bound**: `habitat_half_saturation_mm` at 10,000 (so habitat never saturates in
  rainfall), `permanent_habitat` at 0, `clinical_probability_immune` at its ceiling. The search is flattening
  the climate response so the covariate can carry the geography; that is worth watching, not trusting.
- **MAP's *gambiae* surface is a model, not an observation** (Wiebe et al. 2017: occurrence records plus
  environmental covariates). It is not fitted to case data, so this is not circular, but its assumptions are
  imported wholesale. A coefficient on it is a weaker claim than a coefficient on a measured layer.
