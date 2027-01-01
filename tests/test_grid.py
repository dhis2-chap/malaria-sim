import numpy as np
import pandas as pd
import pytest

xr = pytest.importorskip("xarray")

from malaria_sim import config, grid, rasters


def covariates(days=400, start="2001-01-01", ny=6, nx=7):
    time = pd.date_range(start, periods=days, freq="D")
    t = np.arange(days)[:, None, None]
    y = 14.0 - 0.05 * np.arange(ny)
    x = -15.0 + 0.05 * np.arange(nx)
    rain = np.maximum(0, 8 * np.sin(2 * np.pi * (t - 150) / 365.25)) + np.zeros((1, ny, nx))
    temperature = 28 + 3 * np.sin(2 * np.pi * (t - 60) / 365.25) + np.zeros((1, ny, nx))
    rain[:, 0, 0] = np.nan  # sea
    population = np.full((ny, nx), 2000.0)
    population[-1, -1] = 0.0  # nobody lives here
    return xr.Dataset({"rainfall": (("time", "y", "x"), rain.astype(np.float32)),
                       "mean_temperature": (("time", "y", "x"), temperature.astype(np.float32)),
                       "population": (("y", "x"), population.astype(np.float32))},
                      coords={"time": time, "y": y, "x": x}, attrs={"cell_km": (5.6, 5.4)})


def priors(**options):
    _, merged = config.load({"burn_in_years": 2, **options}, base=grid.default_priors())
    return merged


def test_context_skips_sea_and_empty_cells():
    ctx = grid.context(covariates())
    assert ctx.n_facilities == 6 * 7 - 2 and ctx.n_periods == 400 and ctx.steps_per_period == 1
    assert ctx.grid.shape == (6, 7) and ctx.data["population"].shape == (40, 400)


def test_run_gives_daily_rasters():
    simulated, checkpoint = grid.run(covariates(), priors(), seed=1)
    assert simulated["prevalence"].dims == ("time", "y", "x") and simulated.sizes["time"] == 400
    prevalence = simulated["prevalence"].values
    assert np.isnan(prevalence[:, 0, 0]).all() and np.isnan(prevalence[:, -1, -1]).all()
    assert np.isfinite(prevalence[:, 1, 1]).all() and ((prevalence[:, 1:, 1:-1] >= 0) & (prevalence[:, 1:, 1:-1] <= 1)).all()
    assert float(simulated["incidence"].sum()) > 0
    weighted = grid.population_weighted(simulated)
    assert weighted.dims == ("time",) and np.isfinite(weighted).all()
    assert checkpoint["last_period"] == "2002-02-04" and "dynamics.larval_capacity.spatial" in checkpoint["world"]


def test_travel_between_cells_runs_on_the_grid():
    simulated, _ = grid.run(covariates(days=60), priors(mobility=0.3), seed=2)
    assert np.isfinite(simulated["prevalence"].values[:, 1:, 1:-1]).all()


def test_checkpoint_continues_the_world():
    full = covariates(days=400)
    first, checkpoint = grid.run(full.isel(time=slice(0, 200)), priors(), seed=1)
    second, _ = grid.run(full.isel(time=slice(200, 400)), priors(), seed=2, checkpoint=checkpoint)
    assert second.sizes["time"] == 200
    # No jump at the join: the state carries over (a restart would burn in again).
    jump = np.nanmax(np.abs(second["prevalence"].values[0] - first["prevalence"].values[-1]))
    assert jump < 0.02
    with pytest.raises(ValueError):
        grid.run(full.isel(time=slice(100, 300)), priors(), seed=3, checkpoint=checkpoint)


def test_aggregate_sums_population_and_bilinear_is_exact_for_planes():
    fine_y, fine_x = 14.0 - 0.01 * np.arange(20), -15.0 + 0.01 * np.arange(30)
    fine = xr.DataArray(np.ones((20, 30)), coords={"y": fine_y, "x": fine_x}, dims=("y", "x"))
    coarse_y, coarse_x = 14.02 - 0.05 * np.arange(5), -14.98 + 0.05 * np.arange(6)
    summed = rasters.aggregate(fine, coarse_y, coarse_x, "sum")
    assert summed.sum() == pytest.approx(600) and summed.shape == (5, 6)

    plane = xr.DataArray(2 * coarse_y[:, None] + 3 * coarse_x[None, :], coords={"y": coarse_y, "x": coarse_x},
                         dims=("y", "x"))
    inner_y, inner_x = fine_y[(fine_y <= coarse_y[0]) & (fine_y >= coarse_y[-1])], fine_x[(fine_x >= coarse_x[0]) & (fine_x <= coarse_x[-1])]
    np.testing.assert_allclose(rasters.bilinear(plane, inner_y, inner_x), 2 * inner_y[:, None] + 3 * inner_x[None, :])


def test_fill_nearest_fills_missing_cells():
    values = np.array([[np.nan, np.nan, 1.0], [np.nan, 2.0, np.nan]])
    filled = rasters.fill_nearest(values)
    assert np.isfinite(filled).all() and filled[1, 1] == 2.0 and filled[0, 2] == 1.0


def test_load_regrids_files(tmp_path):
    ds = covariates(days=30)
    rain_path, temp_path, pop_path = tmp_path / "rain.nc", tmp_path / "temp.nc", tmp_path / "pop.nc"
    ds[["rainfall"]].rename(time="t").to_netcdf(rain_path)
    # Temperature on a coarser grid, as ERA5-Land against CHIRPS.
    ds[["mean_temperature"]].isel(y=slice(0, None, 2), x=slice(0, None, 2)).to_netcdf(temp_path)
    pop = xr.Dataset({"pop_total": (("y", "x"), np.full((30, 35), 10.0))},
                     coords={"y": 14.02 - 0.01 * np.arange(30), "x": -15.02 + 0.01 * np.arange(35)})
    pop.to_netcdf(pop_path)
    loaded = rasters.load(rain_path, temp_path, pop_path, start="2001-01-05", end="2001-01-20")
    assert loaded.sizes == {"time": 16, "y": 6, "x": 7}
    assert np.isnan(loaded["mean_temperature"].values[:, 0, 0]).all()  # the sea, from rainfall
    assert np.isfinite(loaded["mean_temperature"].values[:, 1:, 1:]).all()
    assert float(loaded["population"].sum()) == pytest.approx(30 * 35 * 10.0)


def test_degree_of_urbanisation():
    y, x = 14.0 - 0.009 * np.arange(40), -15.0 + 0.009 * np.arange(40)
    people = np.full((40, 40), 50.0)  # rural, about 60 per km2
    people[5:15, 5:15] = 3000.0  # a city of 300,000
    people[25:28, 25:30] = 500.0  # a town of 7,500
    people[35, 35] = 3000.0  # one dense pixel: not a city
    classes = rasters.degree_of_urbanisation(xr.DataArray(people, coords={"y": y, "x": x}, dims=("y", "x")))
    assert (classes[5:15, 5:15] == rasters.URBAN_CENTRE).all()
    assert (classes[25:28, 25:30] == rasters.URBAN_CLUSTER).all()
    assert classes[35, 35] == rasters.RURAL and classes[0, 0] == rasters.RURAL


def test_urban_cells_have_less_transmission():
    ds = covariates(days=60)
    rural = ds.assign(urban_share=(("y", "x"), np.zeros((6, 7))), periurban_share=(("y", "x"), np.zeros((6, 7))))
    urban = rural.assign(urban_share=(("y", "x"), np.ones((6, 7))))
    by_rural, _ = grid.run(rural, priors(urban_habitat_factor=0.1), seed=1)
    by_urban, _ = grid.run(urban, priors(urban_habitat_factor=0.1), seed=1)
    assert float(by_urban["eir"].sum()) < 0.5 * float(by_rural["eir"].sum())


def test_smc_only_where_covered():
    ds = covariates(days=365).assign(smc_coverage=(("y", "x"), np.zeros((6, 7))))
    options = {"smc_start_year": 2000, "smc_first_month": 1, "smc_last_month": 12, "smc_effect": 0.9}
    without, _ = grid.run(ds, priors(**options), seed=1)
    with_smc, _ = grid.run(ds.assign(smc_coverage=(("y", "x"), np.ones((6, 7)))), priors(**options), seed=1)
    np.testing.assert_allclose(without["eir"].values, grid.run(covariates(days=365), priors(), seed=1)[0]["eir"].values, rtol=1e-4)
    assert float(with_smc["incidence"].sum()) < 0.5 * float(without["incidence"].sum())


def test_slow_water_keeps_habitat_after_the_rains():
    ds = covariates(days=365)  # rain from about April to September
    fast, _ = grid.run(ds, priors(water_memory_days=3.0), seed=1, variables="all")
    slow, _ = grid.run(ds, priors(water_memory_days=3.0, slow_water_share=0.8, slow_water_memory_days=90.0), seed=1,
                       variables="all")
    habitat_fast, habitat_slow = fast["habitat"].values[:, 2, 2], slow["habitat"].values[:, 2, 2]
    rainy, after = slice(150, 250), slice(330, 365)
    assert habitat_slow[after].mean() > 2 * habitat_fast[after].mean()
    assert habitat_fast[rainy].mean() > habitat_fast[after].mean()


def test_shared_habitat_noise_is_spatially_smooth():
    ds = covariates(days=250, ny=14, nx=14)
    options = {"habitat_noise_sd": 0.6, "habitat_noise_shared": 1.0, "habitat_noise_modes": 4}

    def moving_spatial_pattern(range_km):
        """How much the pattern over cells moves in time: the spread between cells of log eir about the mean
        over cells, which leaves out what stays fixed (each cell's own capacity and climate)."""
        sim, _ = grid.run(ds, priors(habitat_noise_range_km=range_km, **options), seed=3)
        values = np.log(sim["eir"].values[150:, 1:, 1:-1] + 1e-9)
        return float(np.mean(np.std(values - values.mean(axis=(1, 2), keepdims=True), axis=0)))

    # One anomaly everywhere moves every cell together, so the pattern over cells hardly changes;
    # anomalies of 10 km cover a few cells at a time, so it changes much more.
    assert moving_spatial_pattern(10.0) > 3 * moving_spatial_pattern(0.0)
    assert moving_spatial_pattern(10.0) > moving_spatial_pattern(100.0)


def test_habitat_covariates_scale_the_carrying_capacity():
    """A habitat covariate raises transmission where it is high and leaves the rest of the map alone, and its
    coefficient of 0 (the default) reproduces the simulation that has no covariate at all.

    Read on the EIR, which rises with the carrying capacity throughout; incidence does not, because in a
    saturated place more transmission buys immunity and so fewer clinical cases."""
    cov = covariates()
    wetness = np.zeros(cov["population"].shape, dtype=np.float32)
    wetness[:, wetness.shape[1] // 2:] = 1.0
    with_covariate = cov.assign(gambiae=(("y", "x"), wetness))

    base = priors()
    plain, _ = grid.run(cov, base, 1)
    same, _ = grid.run(with_covariate, base, 1)
    np.testing.assert_allclose(plain["incidence"].values, same["incidence"].values, rtol=1e-5)

    raised = {**base, "dynamics": {**base["dynamics"], "habitat_gambiae": 1.5}}
    changed, _ = grid.run(with_covariate, raised, 1)
    mean = lambda sim, where: float(np.nanmean(sim["eir"].values[:, where]))
    assert mean(changed, wetness == 1.0) > 1.5 * mean(same, wetness == 1.0)
    np.testing.assert_allclose(mean(changed, wetness == 0.0), mean(same, wetness == 0.0), rtol=0.05)


def test_built_up_land_and_mapped_water_change_transmission_where_they_are():
    """Built-up land lowers transmission and mapped water raises it and flattens its season, each only where
    the layer has it; at their defaults (factor 1, share 0) the layers change nothing."""
    cov = covariates()
    half = np.zeros(cov["population"].shape, dtype=np.float32)
    half[:, half.shape[1] // 2:] = 0.5
    layered = cov.assign(built_share=(("y", "x"), half), water_share=(("y", "x"), half))
    base = priors()
    plain, _ = grid.run(cov, base, 1)
    same, _ = grid.run(layered, base, 1)
    np.testing.assert_allclose(plain["incidence"].values, same["incidence"].values, rtol=1e-5)

    mean = lambda sim, where: float(np.nanmean(sim["eir"].values[:, where]))
    built, _ = grid.run(layered, {**base, "dynamics": {**base["dynamics"], "built_habitat_factor": 0.1}}, 1)
    assert mean(built, half > 0) < 0.6 * mean(same, half > 0)
    np.testing.assert_allclose(mean(built, half == 0), mean(same, half == 0), rtol=0.05)
    wet, _ = grid.run(layered, {**base, "climate": {**base["climate"], "water_habitat": 0.8}}, 1)
    assert mean(wet, half > 0) > 1.2 * mean(same, half > 0)
    np.testing.assert_allclose(mean(wet, half == 0), mean(same, half == 0), rtol=0.05)
    spread = lambda sim: float(np.nanstd(np.nanmean(sim["eir"].values[:, half > 0], axis=1)) / np.nanmean(sim["eir"].values[:, half > 0]))
    assert spread(wet) < spread(same)


def test_terrain_housing_height_and_travel_time_act_where_they_are():
    """Relief, valley bottoms, improved housing, the height of houses above the temperature's ground and the
    travel time to care each change a location only where the layer has a value, and nothing at their defaults."""
    cov = covariates()
    half = np.zeros(cov["population"].shape, dtype=np.float32)
    half[:, half.shape[1] // 2:] = 1.0
    layered = cov.assign(relief_m=(("y", "x"), 100 * half), valley_share=(("y", "x"), 0.2 * half),
                         improved_housing=(("y", "x"), 0.8 * half), lift_m=(("y", "x"), 500 * half),
                         travel_minutes=(("y", "x"), 120 * half))
    base = priors()
    plain, _ = grid.run(cov, base, 1)
    same, _ = grid.run(layered, base, 1)
    np.testing.assert_allclose(plain["incidence"].values, same["incidence"].values, rtol=1e-5)

    mean = lambda sim, where, name="eir": float(np.nanmean(sim[name].values[:, where]))
    with_ = lambda module, **values: grid.run(layered, {**base, module: {**base[module], **values}}, 1)[0]
    for module, values, more in (("dynamics", {"relief_habitat_factor": 0.3}, False), ("dynamics", {"valley_habitat": 2.0}, True),
                                 ("dynamics", {"improved_house_exposure": 0.3}, False), ("climate", {"lapse_rate": 6.0}, None)):
        changed = with_(module, **values)
        np.testing.assert_allclose(mean(changed, half == 0), mean(same, half == 0), rtol=0.05)
        ratio = mean(changed, half > 0) / mean(same, half > 0)
        assert ratio > 1.1 if more else ratio < 0.9 if more is False else abs(ratio - 1) > 0.02, (values, ratio)
    level = with_("dynamics", relief_habitat_factor=0.3, place_normalised=1.0)  # moved between cells, not removed
    assert mean(level, half == 0) > 1.2 * mean(same, half == 0) and mean(level, half > 0) < mean(same, half > 0)
    far = with_("dynamics", care_far_share=0.3)
    treated = lambda sim, where: mean(sim, where, "incidence") / mean(sim, where, "clinical_incidence")
    assert treated(far, half > 0) < 0.8 * treated(same, half > 0)
    np.testing.assert_allclose(treated(far, half == 0), treated(same, half == 0), rtol=0.05)


def test_gravity_sends_travellers_to_people_nearby():
    """``Grid.gravity`` averages a value over the population weighted by distance: with no range the whole area
    is one pool, and with one, a place far from the only source draws far less of it."""
    from malaria_sim.space import Grid

    n = 24
    grid_ = Grid(square=np.array([[0, i] for i in range(n)]), shape=(1, n), km=(5.5, 5.5))
    people = np.full(n, 2000.0)
    source = np.array([1.0] * 4 + [0.0] * (n - 4))  # the value is 1 only at the western end

    pooled = float(np.asarray(grid_.gravity(0.0, people)(source)))
    assert pooled == pytest.approx(4 / n, rel=1e-5)  # population is uniform, so just the share of the area

    near, far = (np.asarray(grid_.gravity(40.0, people)(source))[s] for s in (slice(6, 9), slice(21, None)))
    assert far.mean() < 0.25 * near.mean()
    assert np.all(np.diff(np.asarray(grid_.gravity(40.0, people)(source))[4:]) < 0)  # falls off with distance


def test_national_travel_range_lowers_transmission_far_from_the_source():
    """In the simulation, a range on the long-distance travel leaves a place far from the only transmission
    with a lower EIR than pooling the whole area does."""
    cov = covariates(ny=4, nx=24)
    # Transmission only in the west: elsewhere the habitat is nil, so what reaches the east arrives by travel.
    gambiae = np.full(cov["population"].shape, -5.0, dtype=np.float32)
    gambiae[:, :4] = 2.0
    cov = cov.assign(gambiae=(("y", "x"), gambiae))

    def eir(range_km):
        p = priors(habitat_gambiae=2.0, national_travel=0.05, national_travel_range_km=range_km)
        # No random spread between cells, so the two ends differ only by where the travellers come from.
        p = {**p, "dynamics": {**p["dynamics"], "larval_capacity": 0.15}}
        sim, _ = grid.run(cov, p, 1)
        return np.nan_to_num(sim["eir"].values).mean(axis=0)[:, 21:].mean()

    assert eir(40.0) < 0.5 * eir(0.0)


def test_survey_prevalences_are_what_tests_would_find():
    simulated, _ = grid.run(covariates(), priors(), seed=1)
    everything, slide, rapid = (simulated[name].values[:, 1:, 1:-1]
                                for name in ("prevalence", "prevalence_microscopy", "prevalence_rdt"))
    assert (slide <= everything + 1e-6).all() and (slide < everything).any()  # a slide misses thin infections
    assert (rapid >= slide - 1e-6).all() and (rapid <= 1).all()  # a rapid test finds more, and the newly cured
    all_found, _ = grid.run(covariates(), priors(microscopy_detectable_asymptomatic=1.0), seed=1)
    np.testing.assert_allclose(all_found["prevalence_microscopy"].values[:, 1:, 1:-1], everything, atol=1e-6)


def test_slides_find_more_of_the_infections_where_more_are_infected():
    def found(slope, capacity):
        simulated, _ = grid.run(covariates(), priors(detectable_with_prevalence=slope, larval_capacity=capacity), seed=1)
        every, slide = (simulated[name].values[-20:, 1:, 1:-1].mean() for name in ("prevalence", "prevalence_microscopy"))
        return float(every), float(slide / every)

    (low, flat_low), (high, flat_high) = found(0.0, 0.02), found(0.0, 3.0)
    (_, steep_low), (_, steep_high) = found(0.8, 0.02), found(0.8, 3.0)
    assert low < 0.3 < high
    assert steep_low < flat_low and steep_high > flat_high


def test_failing_treatment_leaves_more_prevalence_for_the_same_cases():
    def prevalence_per_case(cure):
        simulated, _ = grid.run(covariates(), priors(treatment_cure=cure, larval_capacity=0.3), seed=1)
        return float(simulated["prevalence"].sum() / simulated["incidence"].sum())

    assert prevalence_per_case(0.4) > 1.1 * prevalence_per_case(1.0)


def test_infectious_split_trades_sporozoite_rate_for_bites():
    def run(split):
        simulated, _ = grid.run(covariates(), priors(infectious_split=split, larval_capacity=0.3), seed=1)
        return {name: float(simulated[name].values[-20:, 1:, 1:-1].mean()) for name in ("eir", "human_biting_rate", "sporozoite_rate")}

    plain, split = run(1.0), run(0.4)
    assert split["human_biting_rate"] > 2 * plain["human_biting_rate"]
    assert split["sporozoite_rate"] < 0.7 * plain["sporozoite_rate"]
    assert 0.5 < split["eir"] / plain["eir"] < 2.0


def test_superinfection_gives_more_cases_for_the_same_prevalence():
    def cases_per_infected(superinfection):
        simulated, _ = grid.run(covariates(), priors(superinfection=superinfection, larval_capacity=0.3), seed=1)
        return float(simulated["clinical_incidence"].sum() / simulated["prevalence"].sum())

    assert cases_per_infected(1.0) > 1.1 * cases_per_infected(0.0)


def test_smc_is_given_in_a_share_of_cells_and_lowers_prevalence_in_children():
    options = {"smc_start_year": 2000, "smc_first_month": 1, "smc_last_month": 12, "smc_effect": 0.3}
    everywhere, _ = grid.run(covariates(days=365), priors(**options), seed=1, variables="all")
    some, _ = grid.run(covariates(days=365), priors(smc_fraction=0.3, **options), seed=1, variables="all")
    given = some["infection_protection"].values[-1, 1:, 1:-1] > 0
    assert 0.15 < given.mean() < 0.45 and (everywhere["infection_protection"].values[-1, 1:, 1:-1] > 0).all()
    ratio = (some["prevalence_microscopy_u5"] / some["prevalence_microscopy"]).values[-1, 1:, 1:-1]
    assert ratio[given].max() < 0.6 * ratio[~given].min()  # 0.3 / 0.4 of children's infections prevented
    np.testing.assert_allclose(ratio[~given], 1.1, atol=0.05)  # under-fives read a little above all ages


def test_age_groups_keep_their_sizes_and_children_differ():
    from malaria_sim.modules.dynamics import PEOPLE

    aged, checkpoint = grid.run(covariates(), priors(age_groups=1.0, burn_in_years=6), seed=1)
    state = checkpoint["state"]["dynamics"] if "state" in checkpoint else checkpoint["dynamics"]
    people = sum(np.asarray(state[name]) for name in PEOPLE if name != "H")  # groups by cells
    np.testing.assert_allclose(people.sum(axis=0), 1.0, atol=1e-4)
    np.testing.assert_allclose(people.mean(axis=1), [0.16, 0.32, 0.52], atol=0.01)
    inside = (slice(None), slice(1, None), slice(1, -1))
    cases, of_children = aged["incidence"].values[inside].sum(), aged["incidence_u5"].values[inside].sum()
    assert 0 < of_children < cases
    # Bitten less, children carry fewer infections than people of all ages.
    assert (aged["prevalence_microscopy_u5"].values[inside].mean() < aged["prevalence_microscopy"].values[inside].mean())

    def child_share(**options):
        simulated, _ = grid.run(covariates(), priors(age_groups=1.0, **options), seed=1)
        return float(simulated["incidence_u5"].values[inside].sum() / simulated["incidence"].values[inside].sum())

    assert child_share(child_susceptibility=0.8, child_care_odds=3.0) > 1.2 * child_share()
    thin, _ = grid.run(covariates(), priors(age_groups=1.0, adult_detectability=0.3, burn_in_years=6), seed=1)
    assert thin["prevalence_microscopy"].values[inside].mean() < aged["prevalence_microscopy"].values[inside].mean()
    np.testing.assert_allclose(thin["prevalence_microscopy_u5"].values[inside], aged["prevalence_microscopy_u5"].values[inside], rtol=1e-4)
    without, _ = grid.run(covariates(), priors(), seed=1)
    assert float(without["incidence_u5"].sum()) == 0


def test_adults_who_clear_carriage_sooner_have_less_for_a_slide_to_find():
    inside = (slice(None), slice(1, None), slice(1, -1))
    same, _ = grid.run(covariates(), priors(age_groups=1.0, burn_in_years=6), seed=1)
    fast, _ = grid.run(covariates(), priors(age_groups=1.0, adult_clearance=5.0, adult_detectability=0.3, burn_in_years=6), seed=1)
    ratio = lambda w: float(w["prevalence_microscopy_adult"].values[inside].mean() / w["prevalence_microscopy_u5"].values[inside].mean())  # noqa: E731
    assert ratio(fast) < 0.6 * ratio(same)
    assert fast["incidence"].values[inside].sum() > 0
    without, _ = grid.run(covariates(), priors(), seed=1)  # no age groups: the adult output is the all-age one
    np.testing.assert_allclose(without["prevalence_microscopy_adult"].values, without["prevalence_microscopy"].values)


def test_care_step_raises_treated_cases_from_its_year():
    inside = (slice(None), slice(1, None), slice(1, -1))
    before, _ = grid.run(covariates(days=730), priors(treatment_seeking=0.3), seed=1)
    after, _ = grid.run(covariates(days=730), priors(treatment_seeking=0.3, care_step=1.5, care_step_after_years=1.0), seed=1)
    ratio = after["incidence"].values[inside].sum(axis=(1, 2)) / before["incidence"].values[inside].sum(axis=(1, 2))
    np.testing.assert_allclose(ratio[:360], 1.0, rtol=1e-3)
    assert ratio[400:].mean() > 1.3


def test_water_memory_differing_between_places_gives_seasons_of_different_timing():
    def timing_spread(**options):  # over two seeds: other differences between places spread the timing too
        total = 0.0
        for seed in (1, 2):
            simulated, _ = grid.run(covariates(days=730), priors(**options), seed=seed)
            cases = simulated["incidence"].values[365:, 1:, 1:-1].reshape(365, -1)
            centre = (np.arange(365)[:, None] * cases).sum(axis=0) / cases.sum(axis=0)  # mean day of a case, per cell
            total += centre.std()
        return total

    field = {"value": 10.0, "facility": {"sd": 1.0, "scale": "log", "spatial_fraction": 1.0, "range_km": 10.0}}
    assert timing_spread(water_memory_days=field) > 1.4 * timing_spread(water_memory_days=10.0)


def test_dry_air_mortality_ends_the_season_sooner():
    def late_share(**options):
        simulated, _ = grid.run(covariates(days=730), priors(larval_capacity=0.6, **options), seed=1)
        cases = simulated["incidence"].values[365:, 1:, 1:-1].sum(axis=(1, 2))
        return cases[:120].sum() / cases.sum()  # January to April: after the rain of the test covariates

    assert late_share(dry_air_mortality=1.5) < 0.7 * late_share(dry_air_mortality=0.0)


def test_dry_air_read_from_humidity_where_the_data_has_it():
    assert abs(rasters.relative_humidity(30.0, 30.0) - 1.0) < 1e-9 and 0.25 < rasters.relative_humidity(30.0, 10.0) < 0.32
    c = covariates(days=730)
    t = np.arange(730)[:, None, None]
    humid = 0.5 + 0.35 * np.sin(2 * np.pi * (t - 150) / 365.25) + np.zeros((1, c.sizes["y"], c.sizes["x"]))  # with the rain
    always = np.full(humid.shape, 0.9)

    def late_share(humidity, **options):
        data = c.assign(relative_humidity=(("time", "y", "x"), humidity.astype(np.float32)))
        simulated, _ = grid.run(data, priors(larval_capacity=0.6, dry_air_mortality=1.0, **options), seed=1)
        cases = simulated["incidence"].values[365:, 1:, 1:-1].sum(axis=(1, 2))
        return cases[:120].sum() / cases.sum()

    # Air that stays humid after the rain keeps the mosquitoes, if the dryness is read from humidity:
    assert late_share(always, dry_air_from_humidity=1.0) > 1.3 * late_share(humid, dry_air_from_humidity=1.0)
    assert abs(late_share(always, dry_air_from_humidity=0.0) - late_share(humid, dry_air_from_humidity=0.0)) < 1e-6


def test_care_season_raises_treated_cases_in_its_months_only():
    inside = (slice(None), slice(1, None), slice(1, -1))
    c = covariates(days=730)
    before, _ = grid.run(c, priors(treatment_seeking=0.3), seed=1)
    after, _ = grid.run(c, priors(treatment_seeking=0.3, care_season=1.5, care_season_first_month=7, care_season_last_month=9), seed=1)
    ratio = after["incidence"].values[inside].sum(axis=(1, 2)) / before["incidence"].values[inside].sum(axis=(1, 2))
    month = c["time"].dt.month.values
    assert ratio[(month >= 7) & (month <= 9)].mean() > 1.3
    assert ratio[(month >= 3) & (month <= 5)].mean() < 1.1  # outside them no more are treated (fewer carriers, if anything)


def test_exposure_season_raises_infection_in_and_after_its_months():
    inside = (slice(None), slice(1, None), slice(1, -1))
    c = covariates(days=730)
    before, _ = grid.run(c, priors(), seed=1)
    after, _ = grid.run(c, priors(exposure_season=0.7, exposure_season_first_month=12, exposure_season_months=3), seed=1)
    ratio = after["eir"].values[inside].sum(axis=(1, 2)) / before["eir"].values[inside].sum(axis=(1, 2))
    month = c["time"].dt.month.values
    second_year = np.arange(len(month)) >= 365
    assert ratio[second_year & ((month == 12) | (month <= 2))].mean() > 1.5
    assert ratio[second_year & (month >= 6) & (month <= 9)].mean() < ratio[second_year & ((month == 12) | (month <= 2))].mean()


def test_spray_rounds_may_move_and_change_product():
    """From the change year the rounds are in other months and the product has another effect."""
    c = covariates(days=1095)
    options = {"irs_start_year": 2000, "irs_sprayed_fraction": 1.0, "irs_round_months": 2, "irs_coverage": 0.9}
    same, _ = grid.run(c, priors(**options), seed=1, variables=("irs_effect",))
    moved, _ = grid.run(c, priors(**options, irs_change_year=2003, irs_round_months_after=9, irs_effect_after=0.5),
                        seed=1, variables=("irs_effect",))
    months, years = same.time.dt.month.values, same.time.dt.year.values
    a, b = (np.nanmean(d["irs_effect"].values.reshape(len(months), -1), axis=1) for d in (same, moved))
    first, last = years == 2001, years == 2003
    assert np.allclose(a[first], b[first])  # the same before the change
    assert a[last & (months == 2)].max() > 0.6 and 0.3 < b[last & (months == 9)].max() < 0.5  # half the effect
    assert b[last & (months == 8)].max() < 0.1  # nothing is left of the old rounds


def test_long_trips_are_adults_where_children_stay_at_home():
    """In a cool place with no transmission of its own, cases come from travel; with children at home they are
    adults' cases, and the share of infections caught away is near one there."""
    c = covariates(days=730)
    cold = c["mean_temperature"].values.copy()
    cold[:, :3] = 12.0  # the north of the grid has no transmission of its own
    c = c.assign(mean_temperature=(("time", "y", "x"), cold))
    names = ("incidence", "incidence_u5", "infections_away_share", "prevalence_microscopy_u5")

    def run(**options):
        simulated, _ = grid.run(c, priors(age_groups=1, national_travel=0.2, larval_capacity=0.6, indoor_buffering=0.0, **options),
                                seed=1, variables=names)
        north = (slice(365, None), slice(1, 3), slice(1, -1))
        cases, small = (float(simulated[n].values[north].sum()) for n in names[:2])
        return cases, small / cases, float(simulated[names[2]].values[north].mean()), float(simulated[names[3]].values[north].mean())

    cases, share_small, away, slide = run()
    cases_home, share_small_home, away_home, slide_home = run(travel_under_five=0.0, travel_school_age=0.3)
    assert cases > 0 and away > 0.9 and away_home > 0.9
    assert share_small_home < 0.2 * share_small and slide_home < 0.2 * slide
    assert cases_home > 0.5 * cases  # the adults travel the more


def test_care_season_may_hold_for_some_years_only():
    inside = (slice(None), slice(1, None), slice(1, -1))
    c = covariates(days=1095)
    season = dict(treatment_seeking=0.3, care_season=1.5, care_season_first_month=7, care_season_last_month=9)
    before, _ = grid.run(c, priors(treatment_seeking=0.3), seed=1)
    after, _ = grid.run(c, priors(**season, care_season_after_years=1, care_season_years=1), seed=1)
    ratio = after["incidence"].values[inside].sum(axis=(1, 2)) / before["incidence"].values[inside].sum(axis=(1, 2))
    month, year = c["time"].dt.month.values, np.arange(1095) // 365
    in_months = (month >= 7) & (month <= 9)
    assert ratio[in_months & (year == 1)].mean() > 1.3
    assert abs(ratio[in_months & (year == 0)].mean() - 1) < 0.02 and ratio[in_months & (year == 2)].mean() < 1.1


def test_spray_products_differ_by_class_and_the_record_does_not_say_how_well_they_work():
    c = covariates(days=1095)
    names = ("irs_effect", "irs_sprayed", "irs_product")
    spray = dict(irs_start_year=2001, irs_sprayed_fraction=1.0, irs_change_year=2002, irs_product=0, irs_product_after=2)
    good, _ = grid.run(c, priors(**spray), seed=1, variables=names)
    poor, _ = grid.run(c, priors(**spray, irs_product_effects=[1.0, 1.0, 0.2]), seed=1, variables=names)
    cell = (slice(None), 2, 2)
    year = c["time"].dt.year.values
    assert np.allclose(good["irs_effect"].values[cell][year == 2001], poor["irs_effect"].values[cell][year == 2001])
    late = year == 2003
    assert poor["irs_effect"].values[cell][late].max() < 0.25 * good["irs_effect"].values[cell][late].max()
    assert np.allclose(good["irs_sprayed"].values[cell], poor["irs_sprayed"].values[cell])  # the record is the same
    assert set(np.unique(good["irs_product"].values[cell][late])) == {3.0} and good["irs_product"].values[cell][year == 2001].max() == 1.0


def test_adult_survival_may_read_the_temperature_the_mosquitoes_experience():
    c = covariates(days=730)
    c["mean_temperature"] = c["mean_temperature"] * 0 + 33.0  # hot: the laboratory curves leave little
    hot = dict(heat_tolerance=6.0)
    air, _ = grid.run(c, priors(**hot), seed=1, variables=("incidence",))
    felt, _ = grid.run(c, priors(**hot, adult_survival_felt=1.0), seed=1, variables=("incidence",))
    assert np.nansum(felt["incidence"].values) > 1.5 * np.nansum(air["incidence"].values)
