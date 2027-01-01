"""Dynamics: a mechanistic model of P. falciparum transmission between people and mosquitoes.

Climate enters only through the entomological parameters from ``climate``, and interventions only through the
multipliers from ``interventions``. The model runs in steps of about a day, with the inputs held constant
within each period. All compartments are fractions of the facility's catchment population (mosquitoes and
larvae per person).

**Mosquitoes.** Larvae ``L`` hatch from eggs laid by all adult females (``egg_rate``), develop at
``larval_development_rate`` and die at a rate set so that a share ``larval_survival`` would reach adulthood
without crowding, raised by density dependence ``(1 + L / K)``. The carrying capacity ``K`` is the facility's
``larval_capacity`` times the rainfall-driven ``habitat``, with autocorrelated noise, and lower where people live
in towns (``urban_factor``), times ``habitat_multiplier`` when the data has it and
``exp(habitat_log_multiplier)``, a log-linear model of the habitat covariates it has. Half the emerging adults
are female. Adult females are susceptible ``Sv``, incubating ``E1-E3`` (three stages, so the extrinsic
incubation period has a realistic, peaked distribution; each stage lasts a third of
1 / ``parasite_development_rate``) or infectious ``Iv``, and die at ``mosquito_mortality`` throughout.
Mosquitoes are infected at ``biting_rate * vector_competence`` times the infectiousness of people.
``infectious_split`` (1 by default) moves transmission between the number of mosquitoes and how often one is
infectious: the chance that a bite on an infectious person infects the mosquito is multiplied by it and the
carrying capacity divided by it, so infectious bites stay about the same while the biting rate rises and
the sporozoite rate falls. Field catches at the same infectious bites count two to three times the bites of
the default at half the sporozoite rate (the disaggregation project's ``docs/calibration.md``, checks 12
and 13).

**People.** Susceptible ``S`` are infected at the force of infection
``biting_rate * mosquito_to_human * Iv * (1 - infection_protection) + imported``, of which a share ``mobility``
is instead the force of infection at nearby facilities (people travel and are bitten there; weighted by
``exp(-distance / mobility_range_km)``; on a grid, between its squares, see ``space.Grid.spreader``), so
epidemics spread between neighbours, and a share ``national_travel`` is the force of infection where its
long-distance travellers go (long trips: to family, markets, seasonal work) -- the population weighted by
``exp(-distance / national_travel_range_km)``, or, with a range of 0, anywhere in the simulated area weighted
by population alone. So places with no local transmission get cases when and where transmission elsewhere is
high, and, with a range, mostly from the populous places near them. They pass the liver stage ``ES``
and then become clinical with probability ``clinical_probability_naive`` or asymptomatic ``A``. Clinical cases
seek care with probability ``treatment_seeking`` and are treated ``T``; the rest stay clinical and untreated
``C`` before becoming asymptomatic. Treated and asymptomatic infections clear to ``R``, who have clinical
immunity: when infected again (through ``ER``) they become clinical only with probability
``clinical_probability_immune``. Immunity wanes back to ``S``. A first episode that is treated (``TS``) leaves
immunity only with probability ``immunity_after_treatment``: clinical immunity comes from long or repeated
exposure, and an infection cured within days adds little. With 1 (the default) every cleared infection
leaves immunity for ``immunity_years``, which gives far too few cases for a given prevalence where nearly
every case is treated at once (Rwanda's community case management; see the disaggregation project's
``docs/calibration.md``). Treated episodes of people who were immune or carriers (``T``) keep their immunity. People are born susceptible and die at a constant
rate. Infectiousness to mosquitoes differs by state (``infectiousness_*``).

People who carry an asymptomatic infection can be infected again (**superinfection**): at ``superinfection``
times the force of infection, and with probability ``clinical_probability_immune``, they get a new clinical
episode, which is treated or not like any other. With ``superinfection`` 0 (the default) a carrier cannot fall
ill until the infection has cleared, which gives too few cases for a given prevalence wherever carriage is
common.

Carriers and untreated cases can be **found and treated later**: at ``carrier_treatment_per_year`` times
``treatment_seeking`` they are tested and treated (a fever of another cause that is tested, a household sweep
by community health workers, care sought late). They count as treated cases, which a facility reports, and
not as new clinical cases, so ``incidence`` can exceed ``clinical_incidence``. With 0 (the default) an
infection that was not treated at once is carried until it clears by itself, which gives too much
prevalence for the cases where testing is easy to get (Rwanda, the south-east of Senegal).

Treatment may **fail to clear** the infection: only the share ``treatment_cure`` of the treated (at once or
found later) are cured; the rest are counted as treated cases and go on as carriers. With 1 (the default)
every treatment cures, as artemisinin combinations nearly do. Where chloroquine was failing (East Africa in
the 1990s: a third to two thirds of treated children still parasitaemic after two weeks) the fever was
treated and the infection stayed, so field studies of those years saw more slide-positive children at the
same infectious bites than a place with working drugs would have.

Care seeking can change over the years: ``care_trend`` is the yearly change of the log odds of
``treatment_seeking`` (a programme of community health workers that grows, fees that are dropped). It moves
how many cases are treated for the same transmission, and so how much prevalence goes with the cases
reported, from year to year. Rwanda's surveyed prevalence fell twelve times from 2017 to 2023 while its
reported cases fell seven times. It can also change at once: from ``care_step_after_years`` after the first period
the log odds are ``care_step`` higher (a fee dropped, community case management opened to adults, a strike).
And it can follow the calendar: in the months ``care_season_first_month`` to ``care_season_last_month`` (the
window may wrap the new year) the log odds are ``care_season`` higher, or lower: health workers who go from
house to house looking for fever in the rainy season, or roads that the rain closes. It may hold for some years only:
from ``care_season_after_years`` after the first period, for ``care_season_years`` years (0: for good).

**Exposure by season.** How much people are bitten can follow the calendar as well: in the months
the ``exposure_season_months`` months from ``exposure_season_first_month`` (the window may wrap the new year) the bites
that reach people are ``exp(exposure_season)`` times as many, for infection of people and of mosquitoes alike.
People who spend evenings and nights in the fields at planting or harvest, or guard crops, are bitten more
than the weather says, so the season of cases need not be the season the rain gives.
``exposure_season`` may differ between places and is 0 by default.

**Age groups** (``age_groups`` 1; off by default). People are then held in three groups: under five, 5 to 14,
and 15 and over, each with all the compartments above (as shares of the whole population). Children are
born susceptible into the first group and move up at 1/5 and 1/10 a year; only the oldest group dies, at the
rate that keeps the groups' sizes constant (``under_five_share`` of the people are under five, twice that are
5 to 14). The groups differ in five ways, each a parameter:

- *bites*: a small child gets ``child_biting`` times the bites of an adult (body surface), a child of 5 to 14
  halfway between; the bites are shared out so that their total is unchanged;
- *travel*: a small child makes ``travel_under_five`` times the long trips of an adult and a child of 5 to 14
  ``travel_school_age`` times (shared out so that ``national_travel`` and ``imported_per_1000_per_year`` stay those of
  the mean person), so where there is little local transmission the cases can be adults' while surveys of small
  children find nothing;
- *care*: the odds that a small child's fever is treated are ``child_care_odds`` times those of others;
- *immunity*: a child with clinical immunity still falls ill more often than an adult: with probability
  ``clinical_probability_immune`` plus ``child_susceptibility`` of the way to ``clinical_probability_naive``
  (half of that for 5 to 14);
- *detection*: adults carry thinner infections: a slide or rapid test finds an asymptomatic adult's infection
  ``adult_detectability`` times as often as a child's;
- *carriage*: adults also clear an asymptomatic infection sooner: ``adult_clearance`` times as fast (1 by
  default). Surveys that test women of 15 to 49 beside small children (Rwanda 2010, 2014-15, 2019-20) find
  a third to a half of the children's slide prevalence in them.

So where transmission is low most cases are adults (many people, more bites, no immunity) while a survey of
small children finds little, and where it is high the cases are children's. Without age groups everyone is
alike and the under-five survey outputs are the all-age ones restated by a fixed curve (below). With them,
``prevalence_microscopy_u5`` and ``prevalence_rdt_u5`` are the first group's own,
``prevalence_microscopy_adult`` is that of people of 15 and over (for surveys that test adults),
``prevalence_microscopy_school`` that of children of 5 to 14 (older field surveys tested children up to 10
or 15, and the standard parasite rate is of ages 2 to 10), and ``incidence_u5`` is the
treated cases among children under five (zero without age groups).

Outputs per period: ``incidence``, the clinical cases that come to the facility for treatment (the cases a
facility can report); ``clinical_incidence``, all clinical cases; ``prevalence``, the share infected at the end
of the period; and ``eir``, infectious bites per person in the period. For comparison with entomological
surveys: ``human_biting_rate``, bites per person in the period by any adult female (what a human landing catch
counts, before nets), and ``sporozoite_rate``, the share of those bites that are infectious (``eir`` over it).

**What a survey would find.** ``prevalence`` counts every infection the model carries, which no field test
does. Two more outputs are made for comparison with household surveys (DHS, MIS, the Malaria Atlas Project's
survey points), both for all ages at the end of the period:

- ``prevalence_microscopy``: clinical and treated infections, and the share
  ``microscopy_detectable_asymptomatic`` of asymptomatic ones (many are too thin for a blood slide; Okell et al.
  2012, Nat Commun 3:1237, find microscopy sees about half of what PCR does, less where transmission is low);
  The share is not the same everywhere: with ``detectable_with_prevalence`` above 0 its log odds rise by
  that much per unit of the log odds of the place's prevalence of every infection, from the drawn share where
  30% are infected. Surveys with both slide and PCR find 20 to 40% of infections by slide where few are
  infected and 80 to 90% where most are (Okell et al. 2012; Whittaker et al. 2021, Lancet Microbe 2:e366);
  0.8 gives about that, 0 the same share everywhere. It applies to the rapid test alike.
  ``detectable_rise`` is the share of the rise kept where more than 30% are infected (1: all of it; 0: the
  share only falls where few are infected and is the drawn one elsewhere).
- ``prevalence_rdt``: the same with ``rdt_detectable_asymptomatic``, plus people treated in the last
  ``rdt_positive_days_after_treatment`` days on average, since the HRP2 antigen that rapid tests detect stays
  in the blood for weeks after cure. They are held in ``H``, which is a count beside the compartments, not one
  of them.

Household surveys examine children under five, so each has an under-five version, ``prevalence_microscopy_u5``
and ``prevalence_rdt_u5``: the all-age value restated for ages 0 to 4 (``malaria_sim.age``, Smith et al. 2007),
lowered by ``smc_child_protection`` where children get seasonal chemoprevention (see ``interventions``). For
other ages (the Malaria Atlas Project's 2 to 10) restate the all-age outputs with ``age.convert_prevalence``.

Before the first period the model runs ``burn_in_years`` of the first year's climate without interventions,
so it starts near its seasonal equilibrium. A continued simulation starts from the checkpoint's state instead.
"""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from ..age import under_five
from ..context import Context
from ..priors import WORLD, Params

NAME = "dynamics"
INPUTS = (
    "biting_rate",
    "egg_rate",
    "larval_survival",
    "larval_development_rate",
    "parasite_development_rate",
    "vector_competence",
    "mosquito_mortality",
    "habitat",
    "biting_multiplier",
    "mosquito_mortality_multiplier",
    "infection_protection",
    "smc_child_protection",
)
OUTPUTS = ("incidence", "clinical_incidence", "prevalence", "eir", "prevalence_microscopy", "prevalence_rdt",
           "prevalence_microscopy_u5", "prevalence_rdt_u5", "incidence_u5", "infections_away_share",
           "prevalence_microscopy_adult", "prevalence_microscopy_school", "human_biting_rate", "sporozoite_rate")
PEOPLE = ("S", "ES", "ER", "C", "T", "TS", "A", "R", "H")  # held per age group when there are age groups
AGE_OUT = (1 / 5, 1 / 10, 0.0)  # a year: the rate of moving up from under five, from 5 to 14, and from 15 and over


def _all_ages(x):
    """A quantity of people summed over the age groups (its first axis), or itself when there are none."""
    return x.sum(axis=0) if x.ndim == 2 else x


def age_shares(under_five_share):
    """The share of people in each age group. With children moving up at ``AGE_OUT`` and deaths only in the
    oldest group, the 5 to 14 are twice the under-fives and the rest are 15 and over."""
    return jnp.stack([under_five_share, 2 * under_five_share, 1 - 3 * under_five_share])
COMPARTMENTS = ("L", "Sv", "E1", "E2", "E3", "Iv", "S", "ES", "ER", "C", "T", "TS", "A", "R", "H")
EIP_STAGES = 3


def _leave(x, rate, h):
    """Amount leaving a compartment with total exit rate ``rate`` over ``h`` days."""
    return x * (1 - jnp.exp(-rate * h))


def _split(x, rates: dict, h) -> dict:
    """Split what leaves ``x`` over ``h`` days between competing exits in proportion to their rates."""
    total = sum(rates.values())
    out = _leave(x, total, h)
    return {name: out * rate / jnp.maximum(total, 1e-12) for name, rate in rates.items()}


def _neighbours(distances, range_km):
    """Where a facility's travellers go: other facilities weighted by ``exp(-distance / range_km)``, rows summing
    to one (to itself when it has no neighbours)."""
    distances = jnp.asarray(distances)
    n = len(distances)
    weight = jnp.exp(-distances / range_km) * (1 - jnp.eye(n))
    total = weight.sum(axis=1, keepdims=True)
    return jnp.where(total > 1e-12, weight / jnp.maximum(total, 1e-12), jnp.eye(n))


# Gridded covariates of larval habitat that climate and urbanisation miss. Each has a coefficient
# ``habitat_<name>``: the change in log carrying capacity per standardised unit of it. Together they replace the
# per-region ``habitat_multiplier`` a calibration fits, which has one free number per region and so cannot be
# wrong anywhere it is fitted, nor say anything anywhere it is not.
HABITAT_COVARIATES = ("gambiae", "arabiensis", "funestus", "melas")


def habitat_log_multiplier(ctx: Context, p: Params):
    """Log larval habitat from the habitat covariates the data has, (facilities,) or 0.0 if it has none.

    Each covariate in ``HABITAT_COVARIATES`` that is in the data contributes ``habitat_<name>`` times its value.
    The covariates are expected standardised (mean 0, sd 1 over the populated cells), so the coefficients are
    comparable with one another and a prior on them does not depend on the units of the layer."""
    terms = [p(f"habitat_{name}") * jnp.asarray(ctx.data[name])[:, 0]
             for name in HABITAT_COVARIATES if name in ctx.data]
    return sum(terms) if terms else 0.0


def urban_factor(ctx: Context, p: Params):
    """Larval habitat per person relative to the countryside, by how urban the location's people are.

    Towns and cities have less breeding habitat per person (paved and drained ground, piped water, crowding)
    and better housing, so transmission is much lower there. With ``urban_share`` and ``periurban_share`` in the
    data (the share of people in urban centres and in other urban clusters, see ``rasters``), the carrying
    capacity is the mean over the location's people of 1 (rural), ``periurban_habitat_factor`` or
    ``urban_habitat_factor``. Without them it is 1.

    The urban shares come from where people are dense. With ``built_share`` in the data (the share of the
    location's land that is built up, from a land cover map) the capacity is further multiplied by
    ``built_habitat_factor ** built_share ** built_shape``: the factor is the habitat of a location that is
    built up all over, and the shape (0.5) lets a location that is a quarter built up have half of that
    effect on the log scale, since people live in the built part. A factor of 1 (the default) is no effect.

    Three more layers act the same way where the data has them, each with a default of no effect:

    - ``relief_m`` (the standard deviation of height inside the location, m): steep ground drains, so the
      capacity is multiplied by ``relief_habitat_factor ** (relief_m / 100)``;
    - ``valley_share`` (the share of the location that is flat valley bottom): water stays there, so the
      capacity is multiplied by ``1 + valley_habitat * (1 - exp(-valley_share / valley_reach_share))``;
    - ``improved_housing`` (the share of houses with closed eaves, screens or modern walls and roofs): fewer
      mosquitoes get in, so the people in them are bitten ``improved_house_exposure`` times as often and the
      location's mean is ``1 - improved_housing * (1 - improved_house_exposure)``. It scales the capacity
      like the rest, which is the same thing for the bites people get and their consequences; the stored
      biting rate is then the one people receive.

    With ``place_normalised`` at 1 the product of these three is divided by its mean over people, so that
    they move habitat between locations and leave the level of the whole area to ``larval_capacity``."""
    built = 1.0
    if "built_share" in ctx.data:
        share = jnp.clip(jnp.asarray(ctx.data["built_share"])[:, 0], 0.0, 1.0)
        built = p("built_habitat_factor") ** (share ** p("built_shape"))
    place = jnp.ones(len(ctx.data["population"]))
    if "relief_m" in ctx.data:
        place = place * p("relief_habitat_factor") ** (jnp.clip(jnp.asarray(ctx.data["relief_m"])[:, 0], 0.0, None) / 100.0)
    if "valley_share" in ctx.data:
        valley = jnp.clip(jnp.asarray(ctx.data["valley_share"])[:, 0], 0.0, 1.0)
        place = place * (1 + p("valley_habitat") * (1 - jnp.exp(-valley / p("valley_reach_share"))))
    if "improved_housing" in ctx.data:
        housed = jnp.clip(jnp.asarray(ctx.data["improved_housing"])[:, 0], 0.0, 1.0)
        place = place * (1 - housed * (1 - p("improved_house_exposure")))
    built = built * place / _mean_over_people(ctx, place) ** p("place_normalised")
    if "urban_share" not in ctx.data:
        return built
    urban = jnp.asarray(ctx.data["urban_share"])[:, 0]
    periurban = jnp.asarray(ctx.data.get("periurban_share", ctx.data["urban_share"] * 0))[:, 0]
    return built * ((1 - urban - periurban) + urban * p("urban_habitat_factor") + periurban * p("periurban_habitat_factor"))


def care_reach(ctx: Context, p: Params):
    """The share of the usual care seeking that a location far from a health facility keeps.

    With ``travel_minutes`` in the data (the mean travel time to the nearest facility) it is
    ``care_far_share + (1 - care_far_share) * exp(-travel_minutes / care_travel_minutes)``: care seeking
    falls with the time it takes and levels off at ``care_far_share`` of what people beside a facility do.
    A far share of 1 (the default) is no effect. With ``place_normalised`` at 1 it is divided by its mean
    over people, so that ``treatment_seeking`` stays the care seeking of the average person."""
    if "travel_minutes" not in ctx.data:
        return 1.0
    minutes = jnp.clip(jnp.asarray(ctx.data["travel_minutes"])[:, 0], 0.0, None)
    far = p("care_far_share")
    reach = far + (1 - far) * jnp.exp(-minutes / p("care_travel_minutes"))
    return reach / _mean_over_people(ctx, reach) ** p("place_normalised")


def _mean_over_people(ctx: Context, values):
    people = jnp.nan_to_num(jnp.asarray(ctx.data["population"])[:, 0])
    return jnp.sum(values * people) / jnp.maximum(jnp.sum(people), 1e-9)


def _travel(ctx: Context, range_km):
    """The function that averages a value per facility over the places its travellers go."""
    if ctx.grid is not None:
        return ctx.grid.spreader(range_km)  # by FFT, without a matrix over thousands of cells
    neighbours = _neighbours(ctx.distances(), range_km)
    return lambda values: neighbours @ values


def _national(ctx: Context, range_km):
    """Where long-distance travellers go: to people, and less often the further away they are.

    The destination is the population weighted by ``exp(-distance / national_travel_range_km)``, so a place is
    seeded mostly from the populous places near it. With a range of 0 the distance term drops out and every
    location draws from the same country-wide pool, which is what the model did before the range existed and
    what it still does by default. Without a range, a region 700 km from the one outbreak is seeded as heavily
    per head as its neighbour."""
    people = jnp.asarray(ctx.data["population"][:, 0])
    if ctx.grid is not None:
        return ctx.grid.gravity(range_km, people)
    total = jnp.sum(people)
    if range_km is None or range_km <= 0:
        return lambda values: jnp.sum(people * values) / jnp.maximum(total, 1e-9)
    weight = jnp.exp(-jnp.asarray(ctx.distances()) / range_km) * people[None, :]
    weight = weight / jnp.maximum(weight.sum(axis=1, keepdims=True), 1e-9)
    return lambda values: weight @ values


def step(s: dict, x: dict, k: dict, h) -> tuple[dict, dict]:
    """Advance the state by ``h`` days; ``x`` holds this period's inputs and ``k`` the facility constants."""
    bite = x["biting_rate"] * x["biting_multiplier"]
    mu_v = x["mosquito_mortality"] * x["mosquito_mortality_multiplier"]
    # ``k["bites"]`` is each age group's bites relative to the mean person (1.0 without age groups).
    infectious = _all_ages(k["bites"] * (k["inf_c"] * s["C"] + k["inf_t"] * (s["T"] + s["TS"]) + k["inf_a"] * s["A"]))
    lam_v = bite * x["exposure"] * x["vector_competence"] * k["split"] * infectious
    local = bite * x["exposure"] * k["b"] * s["Iv"] * (1 - x["infection_protection"])
    away = k["travel"](local)
    pooled = k["national"](local)  # where long-distance travellers go, by population and distance
    # ``k["travels"]`` is each age group's long-distance travel relative to the mean person (1.0 without age
    # groups): where children stay at home, infections caught elsewhere are adults' infections.
    travelling = jnp.minimum(k["national_travel"] * k["travels"], 1 - k["mobility"])
    lam_away = (travelling * pooled + k["imported"] * k["travels"]) * k["bites"]
    lam_h = ((1 - k["mobility"] - travelling) * local + k["mobility"] * away) * k["bites"] + lam_away

    # Larvae: eggs in; development and density-dependent death out (exact for constant inflow over the step).
    survival = jnp.clip(x["larval_survival"], 1e-3, 1.0)
    develop = x["larval_development_rate"]
    capacity = jnp.maximum(x["capacity"], 1e-9)
    adults = s["Sv"] + s["E1"] + s["E2"] + s["E3"] + s["Iv"]
    eggs = x["egg_rate"] * adults
    rate_l = develop + develop * (1 - survival) / survival * (1 + s["L"] / capacity) + 1e-9
    keep_l = jnp.exp(-rate_l * h)
    larvae = s["L"] * keep_l + eggs * (1 - keep_l) / rate_l
    emerged = 0.5 * develop * 0.5 * (s["L"] + larvae) * h

    # Adult mosquitoes.
    progress = EIP_STAGES * x["parasite_development_rate"]
    sv = _split(s["Sv"], {"infected": lam_v, "die": mu_v}, h)
    e1 = _split(s["E1"], {"on": progress, "die": mu_v}, h)
    e2 = _split(s["E2"], {"on": progress, "die": mu_v}, h)
    e3 = _split(s["E3"], {"on": progress, "die": mu_v}, h)
    iv_out = _leave(s["Iv"], mu_v, h)

    # People.
    mu_h = k["death"]  # per age group with age groups
    sh = _split(s["S"], {"infected": lam_h, "die": mu_h}, h)
    es = _split(s["ES"], {"on": k["liver"], "die": mu_h}, h)
    er = _split(s["ER"], {"on": k["liver"], "die": mu_h}, h)
    # Care seeking this period: the odds of ``treatment_seeking`` times ``x["care"]`` (``care_trend``).
    odds = k["treatment"] / (1 - k["treatment"]) * x["care"] * k["care_odds"]
    treatment = odds / (1 + odds)
    found_rate = k["found"] * treatment
    c = _split(s["C"], {"on": k["recover_c"], "found": found_rate, "die": mu_h}, h)
    t = _split(s["T"], {"on": k["recover_t"], "die": mu_h}, h)
    ts = _split(s["TS"], {"on": k["recover_t"], "die": mu_h}, h)  # treated in a first episode, without immunity
    clinical_immune = k["clinical_immune"] + k["susceptibility"] * (k["clinical_naive"] - k["clinical_immune"])
    a = _split(s["A"], {"on": k["recover_a"] * k["clearance"], "ill": k["superinfection"] * lam_h * clinical_immune,
                        "found": found_rate, "die": mu_h}, h)
    r = _split(s["R"], {"wane": k["waning"], "infected": lam_h, "die": mu_h}, h)
    first_clinical = es["on"] * k["clinical_naive"] + er["on"] * clinical_immune
    asymptomatic = es["on"] + er["on"] - first_clinical
    clinical = first_clinical + a["ill"]  # with the episodes of carriers infected again
    treated = clinical * treatment
    treated_naive = es["on"] * k["clinical_naive"] * treatment
    untreated = clinical - treated
    found = a["found"] + c["found"]  # carriers and untreated cases tested and treated later
    deaths = sh["die"] + es["die"] + er["die"] + c["die"] + t["die"] + ts["die"] + a["die"] + r["die"]
    immune_after = ts["on"] * k["immunity_after_treatment"]
    cure = k["treatment_cure"]  # the rest of the treated keep their infection, as carriers

    new = {
        "L": larvae,
        "Sv": s["Sv"] - sv["infected"] - sv["die"] + emerged,
        "E1": s["E1"] - e1["on"] - e1["die"] + sv["infected"],
        "E2": s["E2"] - e2["on"] - e2["die"] + e1["on"],
        "E3": s["E3"] - e3["on"] - e3["die"] + e2["on"],
        "Iv": s["Iv"] - iv_out + e3["on"],
        "S": s["S"] - sh["infected"] - sh["die"] + r["wane"] + k["born"] * _all_ages(deaths) + ts["on"] - immune_after,
        "ES": s["ES"] - es["on"] - es["die"] + sh["infected"],
        "ER": s["ER"] - er["on"] - er["die"] + r["infected"],
        "C": s["C"] - c["on"] - c["found"] - c["die"] + untreated,
        "T": s["T"] - t["on"] - t["die"] + cure * (treated - treated_naive + found),
        "TS": s["TS"] - ts["on"] - ts["die"] + cure * treated_naive,
        "A": s["A"] - a["on"] - a["ill"] - a["found"] - a["die"] + asymptomatic + c["on"] + (1 - cure) * (treated + found),
        "R": s["R"] - r["wane"] - r["infected"] - r["die"] + t["on"] + immune_after + a["on"],
        # Cured but still positive by rapid test. Counted beside the compartments (these people are in R, or
        # wherever they went since), so it is left out of the population balance.
        "H": s["H"] - _leave(s["H"], k["rdt_clear"] + mu_h, h) + t["on"] + ts["on"],
    }
    if s["S"].ndim == 2:  # growing up: out of each group at its rate, into the next
        for name in PEOPLE:
            up = _leave(new[name], k["age_out"], h)
            new[name] = new[name] - up + jnp.concatenate([jnp.zeros_like(up[:1]), up[:-1]])
    all_treated = treated + found
    at_risk = s["S"] + s["R"]
    flows = {"treated": _all_ages(all_treated), "clinical": _all_ages(clinical), "bites": bite * s["Iv"] * h,
             "biting": bite * adults * h, "infected": _all_ages(lam_h * at_risk) * h, "infected_away": _all_ages(lam_away * at_risk) * h,
             "treated_u5": all_treated[0] if all_treated.ndim == 2 else jnp.zeros_like(all_treated)}
    return new, flows


DETECTABLE_AT = float(jnp.log(0.3 / 0.7))  # log odds of the prevalence at which the drawn detectable shares hold


def simulate_periods(state: dict, xs: dict, k: dict, steps: int) -> tuple[dict, dict]:
    """Run the model over periods; ``xs`` holds per-period inputs with periods first."""

    def period(s, x):
        h = x["days"] / steps

        def body(_, carry):
            s, acc = carry
            s, flows = step(s, x, k, h)
            return s, {name: acc[name] + flows[name] for name in acc}

        zeros = jnp.zeros_like(s["Iv"])
        s, acc = jax.lax.fori_loop(0, steps, body, (s, {"treated": zeros, "clinical": zeros, "bites": zeros,
                                                        "biting": zeros, "infected": zeros, "infected_away": zeros,
                                                        "treated_u5": zeros}))
        patent = s["C"] + s["T"] + s["TS"]
        # Carriers' infections are thicker where more people are infected, so tests find more of them there.
        everyone = jnp.clip(_all_ages(patent + s["A"]), 1e-4, 1 - 1e-4)
        above = jnp.log(everyone / (1 - everyone)) - DETECTABLE_AT
        lift = k["detectable_with_prevalence"] * jnp.where(above > 0, k["detectable_rise"] * above, above)

        def seen(share):
            share = share * k["detectability"]
            inside = jnp.clip(share, 1e-4, 1 - 1e-4)
            return jnp.where(lift == 0, share, jax.nn.sigmoid(jnp.log(inside / (1 - inside)) + lift))

        slide = patent + seen(k["microscopy_a"]) * s["A"]
        rapid = patent + seen(k["rdt_a"]) * s["A"] + s["H"]
        out = {**acc, "prevalence": _all_ages(patent + s["A"]), "prevalence_microscopy": _all_ages(slide),
               "prevalence_rdt": jnp.minimum(_all_ages(rapid), 1.0)}
        if patent.ndim == 2:  # the under-fives' own, as a share of them
            out |= {"slide_u5": slide[0] / k["share"][0], "rapid_u5": jnp.minimum(rapid[0] / k["share"][0], 1.0),
                    "slide_adult": slide[2] / k["share"][2], "slide_school": slide[1] / k["share"][1]}
        return s, out

    return jax.lax.scan(period, state, xs)


def initial_state(capacity, share=None) -> dict:
    """``share``: the share of people in each age group, (groups, 1), when there are age groups."""
    zeros = jnp.zeros_like(capacity)
    start = {**{name: zeros for name in COMPARTMENTS}, "L": 0.5 * capacity, "Sv": 0.1 * capacity, "S": zeros + 0.95,
             "A": zeros + 0.05}
    if share is not None:
        start |= {name: share * start[name][None, :] for name in PEOPLE}
    return start


def run(ctx: Context, p: Params, inputs: dict, state: dict | None) -> tuple[dict, dict]:
    n, m = ctx.n_facilities, ctx.n_periods
    k = {
        "b": p.per_facility("mosquito_to_human"),
        "liver": 1 / p.per_facility("liver_stage_days"),
        "clinical_naive": p.per_facility("clinical_probability_naive"),
        "clinical_immune": p.per_facility("clinical_probability_immune"),
        "treatment": jnp.clip(p.per_facility("treatment_seeking") * care_reach(ctx, p), 1e-4, 1 - 1e-4),
        "recover_c": 1 / p.per_facility("untreated_clinical_days"),
        "recover_t": 1 / p.per_facility("treated_days"),
        "recover_a": 1 / p.per_facility("asymptomatic_days"),
        "waning": 1 / (365.25 * p.per_facility("immunity_years")),
        "immunity_after_treatment": p.per_facility("immunity_after_treatment"),
        "treatment_cure": p.per_facility("treatment_cure"),
        "split": p.per_facility("infectious_split"),
        "inf_c": p.per_facility("infectiousness_clinical"),
        "inf_t": p.per_facility("infectiousness_treated"),
        "inf_a": p.per_facility("infectiousness_asymptomatic"),
        "superinfection": p.per_facility("superinfection"),
        "found": p.per_facility("carrier_treatment_per_year") / 365.25,
        "microscopy_a": p.per_facility("microscopy_detectable_asymptomatic"),
        "rdt_a": p.per_facility("rdt_detectable_asymptomatic"),
        "detectable_with_prevalence": p.per_facility("detectable_with_prevalence"),
        "detectable_rise": p.per_facility("detectable_rise"),
        "rdt_clear": 1 / p.per_facility("rdt_positive_days_after_treatment"),
        "imported": p.per_facility("imported_per_1000_per_year") / 1000 / 365.25,
        "death": 1 / (365.25 * p.per_facility("life_expectancy_years")),
        "mobility": p.per_facility("mobility"),
        "travel": _travel(ctx, p("mobility_range_km")),
        "national_travel": p.per_facility("national_travel"),
        "national": _national(ctx, p("national_travel_range_km")),
        # Without age groups: one kind of person, and whoever dies is born again.
        "bites": 1.0, "travels": 1.0, "care_odds": 1.0, "susceptibility": 0.0, "detectability": 1.0, "clearance": 1.0,
        "born": 1.0,
    }
    aged = bool(float(p("age_groups")))
    if aged:
        share = age_shares(p("under_five_share"))
        column = lambda values: jnp.stack([jnp.asarray(v, dtype=float) for v in values])[:, None]  # noqa: E731
        bites = jnp.stack([p("child_biting"), (1 + p("child_biting")) / 2, 1.0])
        travels = jnp.stack([p("travel_under_five"), p("travel_school_age"), 1.0])
        k |= {
            "share": share[:, None],
            "bites": (bites / (share * bites).sum())[:, None],
            "travels": (travels / (share * travels).sum())[:, None],
            "care_odds": column([p("child_care_odds"), 1.0, 1.0]),
            "susceptibility": column([p("child_susceptibility"), p("child_susceptibility") / 2, 0.0]),
            "detectability": column([1.0, 1.0, p("adult_detectability")]),
            "clearance": column([1.0, 1.0, p("adult_clearance")]),
            "age_out": column(AGE_OUT) / 365.25,
            # Only the oldest die, at the rate that balances those who join them; the dead are born as under-fives.
            "death": column([0.0, 0.0, share[1] * AGE_OUT[1] / share[2]]) / 365.25,
            "born": column([1.0, 0.0, 0.0]),
        }
    capacity = p.per_facility("larval_capacity") * urban_factor(ctx, p) / p.per_facility("infectious_split")
    if "habitat_multiplier" in ctx.data:  # what climate and urbanisation miss, from calibration (see grid)
        capacity = capacity * jnp.asarray(ctx.data["habitat_multiplier"])[:, 0]
    capacity = capacity * jnp.exp(habitat_log_multiplier(ctx, p))

    # Autocorrelated noise on the larval habitat: weather and water management that the covariates miss.
    ar = p("habitat_noise_ar") ** (1 / ctx.per_month)
    noise_sd = p("habitat_noise_sd")
    innovations = numpyro.sample("habitat_noise_innovations", dist.Normal(0, 1).expand([m, n]))
    # A share ``habitat_noise_shared`` of the innovations is shared between places, so the noise does not
    # average away when they are summed to districts or regions. With ``habitat_noise_range_km`` 0 that share is
    # one value for everywhere; above 0 it is ``habitat_noise_modes`` smooth fields of that length scale, each
    # with its own series over time, so an anomaly covers an area rather than the whole map.
    shared = p("habitat_noise_shared")
    range_km = p("habitat_noise_range_km")
    if range_km > 0:
        modes = int(p("habitat_noise_modes"))
        with numpyro.plate("habitat_noise_field", ctx.n_spatial_white * modes):
            white = numpyro.sample("habitat_noise_white", dist.Normal(0, 1), infer=WORLD)
        fields = jnp.stack([ctx.spatial_field(range_km, part) for part in jnp.split(white, modes)])
        weights = numpyro.sample("habitat_noise_weights", dist.Normal(0, 1).expand([m, modes]))
        common = (weights @ fields) / jnp.sqrt(modes)  # (periods, facilities), unit variance
    else:
        common = numpyro.sample("habitat_noise_common", dist.Normal(0, 1).expand([m]))[:, None]
    innovations = jnp.sqrt(shared) * common + jnp.sqrt(1 - shared) * innovations
    previous = state["noise"] if state else jnp.zeros(n)

    def ar_step(prev, z):
        value = ar * prev + noise_sd * jnp.sqrt(1 - ar**2) * z
        return value, value

    last_noise, noise = jax.lax.scan(ar_step, previous, innovations)

    def per_period(name):
        return jnp.broadcast_to(jnp.asarray(inputs[name], dtype=float), (n, m)).T

    xs = {name: per_period(name) for name in INPUTS if name != "habitat"}
    # Slow change in larval habitat (development, drainage, land use, vector control not modelled otherwise).
    elapsed_years = jnp.asarray(ctx.elapsed_periods) / ctx.per_year
    trend = jnp.exp(elapsed_years[:, None] * p.per_facility("habitat_trend")[None, :])
    xs["capacity"] = capacity[None, :] * per_period("habitat") * jnp.exp(noise) * trend
    # Slow change in care seeking (community health workers, fees, access): the odds change by this a year.
    xs["care"] = jnp.exp(elapsed_years[:, None] * p.per_facility("care_trend")[None, :]
                         + (elapsed_years[:, None] >= p("care_step_after_years")) * p.per_facility("care_step")[None, :])
    months, first, last = jnp.asarray(ctx.months), p("care_season_first_month"), p("care_season_last_month")
    in_season = jnp.where(first <= last, (months >= first) & (months <= last), (months >= first) | (months <= last))
    # The seasonal change may hold for some years only (a programme of house-to-house sweeps that starts or ends).
    since = elapsed_years - p("care_season_after_years")
    in_years = (since >= 0) & ((p("care_season_years") <= 0) | (since < p("care_season_years")))
    xs["care"] = xs["care"] * jnp.exp((in_season & in_years)[:, None] * p.per_facility("care_season")[None, :])
    # People's exposure to bites can follow the calendar too (nights in the fields at planting or harvest).
    exposed = jnp.mod(months - p("exposure_season_first_month"), 12) < p("exposure_season_months")
    xs["exposure"] = jnp.exp(exposed[:, None] * p.per_facility("exposure_season")[None, :])
    xs["days"] = jnp.asarray(ctx.days)

    steps = ctx.steps_per_period
    if state:
        start = {name: state[name] if name in state else jnp.zeros(n) for name in COMPARTMENTS}  # H is newer
        if aged and start["S"].ndim == 1:  # a checkpoint from before the age groups: the same in every group
            start |= {name: k["share"] * start[name][None, :] for name in PEOPLE}
    else:
        # The first year again and again, looped rather than tiled so a daily grid of many cells fits in memory.
        year = ctx.first_year
        burn_in = {name: value[:year] for name, value in xs.items()}
        burn_in["capacity"] = capacity[None, :] * per_period("habitat")[:year]
        # Without interventions by default. With ``burn_in_with_interventions`` the first year's interventions are
        # taken to have been there all along; otherwise a world whose nets or chemoprevention began before the
        # first period starts above its own level and falls towards it for years.
        if not float(p("burn_in_with_interventions")):
            for name, neutral in (("biting_multiplier", 1.0), ("mosquito_mortality_multiplier", 1.0),
                                  ("infection_protection", 0.0)):
                burn_in[name] = jnp.full_like(burn_in[name], neutral)
        start = jax.lax.fori_loop(0, int(p("burn_in_years")),
                                  lambda _, s: simulate_periods(s, burn_in, k, steps)[0],
                                  initial_state(capacity, k["share"] if aged else None))

    final, out = simulate_periods(start, xs, k, steps)
    population = jnp.asarray(ctx.data["population"])
    children = 1 - jnp.asarray(inputs["smc_child_protection"])
    outputs = {
        "prevalence_microscopy_u5": (out["slide_u5"].T if aged else under_five(out["prevalence_microscopy"].T)) * children,
        "prevalence_rdt_u5": (out["rapid_u5"].T if aged else under_five(out["prevalence_rdt"].T)) * children,
        "prevalence_microscopy_adult": out["slide_adult"].T if aged else out["prevalence_microscopy"].T,
        "prevalence_microscopy_school": out["slide_school"].T if aged else out["prevalence_microscopy"].T,
        "incidence_u5": out["treated_u5"].T * population,
        "incidence": out["treated"].T * population,
        "clinical_incidence": out["clinical"].T * population,
        "prevalence": out["prevalence"].T,
        "prevalence_microscopy": out["prevalence_microscopy"].T,
        "prevalence_rdt": out["prevalence_rdt"].T,
        "eir": out["bites"].T,
        # What entomological surveys measure: bites per person in the period by any adult female (a human
        # landing catch), and the share of those mosquitoes that are infectious (0 where nothing bites).
        "human_biting_rate": out["biting"].T,
        "sporozoite_rate": (out["bites"] / jnp.maximum(out["biting"], 1e-12)).T,
        # Of the period's new infections, the share caught on long trips or abroad: what a case investigation
        # that asks for travel would find (0 where nobody was infected).
        "infections_away_share": (out["infected_away"] / jnp.maximum(out["infected"], 1e-12)).T,
    }
    return outputs, {**final, "noise": last_noise}
