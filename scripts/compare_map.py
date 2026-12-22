"""Compare the simulation's prevalence against the Malaria Atlas Project's PfPR 2-10 surface.

MAP's parasite rate comes from parasitaemia surveys, so unlike the routine case counts the model is fitted to it
does not depend on how hard anyone looks for cases. That makes it the one check that can tell a region of genuinely
high transmission from a region that is merely well surveilled.

Two things have to be reconciled before the numbers mean anything:

* **Age.** The model has no age structure, so its prevalence is all-age; MAP reports the parasite rate in 2-10 year
  olds, the field's standard. ``convert_prevalence`` is the Smith et al. (2007) age-standardisation, transcribed
  from the ``malariaAtlas`` R package (``convertPrevalence.R``, by Nick Golding and Dave Smith).
* **Grid.** MAP is on a 0.0417 degree grid, the simulation usually on 0.05; MAP is interpolated onto the
  simulation's cells, and both are then averaged over each region, weighted by population.

Fetch the rasters first (about 0.6 MB a year, EPSG:4326, bands Data / sparse-population mask / LCI / UCI)::

    curl -G https://data.malariaatlas.org/geoserver/Malaria/ows \\
        --data-urlencode service=WCS --data-urlencode version=2.0.1 \\
        --data-urlencode request=GetCoverage --data-urlencode format=image/tiff \\
        --data-urlencode coverageId=Malaria__202608_Global_Pf_Parasite_Rate \\
        --data-urlencode 'subset=Lat(12.2,16.9)' --data-urlencode 'subset=Long(-17.7,-11.3)' \\
        --data-urlencode 'subset=time("2023-01-01T00:00:00.000Z")' -o pfpr_2023.tif

then, since reading a GeoTIFF needs ``tifffile``, which the project does not depend on::

    uv run --extra grid --group dev --with tifffile python scripts/compare_map.py \\
        output/grid_senegal/run4/world_1.nc ~/Data/CH/map-senegal --regions ~/Data/CH/chap_SEN_admin1_monthly.geojson
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from malaria_sim import rasters

# Smith, D. L. et al. Standardizing estimates of the Plasmodium falciparum parasite rate. Malar J 6, 131 (2007).
PF_SMITH_2007 = (1.807675, 0.446326, 0.070376, 9.422033)  # b, s, c, alpha
# The proportion of the population in each year of age, 0 to 84, as used in that paper: single years to 30, then
# five-year bands.
SAMPLE_WEIGHTS = np.array(
    [0.03916203, 0.04464933, 0.0464907, 0.04703639, 0.04468962, 0.04430289, 0.04088593, 0.04048751,
     0.0385978, 0.03586601, 0.03665516, 0.02850493, 0.03038655, 0.02493861, 0.02169105, 0.01506840,
     0.01481482, 0.01519726, 0.01474023, 0.01553814, 0.01193805, 0.01220409, 0.01202119, 0.01202534,
     0.01283806, 0.01083728, 0.01095784, 0.01092874, 0.01067932, 0.01137331]
    + [0.01035001] * 5 + [0.008342426] * 5 + [0.00660059] * 5 + [0.004597861] * 5
    + [0.003960774] * 5 + [0.003045687] * 5 + [0.002761077] * 5 + [0.001275367] * 20
)
BANDS = {"data": 0, "sparse": 1, "lci": 2, "uci": 3}
NODATA = -9999.0


def _observed(age: np.ndarray, p_prime: np.ndarray, params=PF_SMITH_2007) -> np.ndarray:
    """Prevalence seen at each age: true prevalence times the test's sensitivity at that age."""
    b, s, c, alpha = params
    true = p_prime[:, None] * (1 - np.exp(-b * age[None, :]))
    sensitivity = 1 - s * (1 - np.minimum(1.0, np.exp(-c * (age - alpha))))
    return true * sensitivity[None, :]


def _over_ages(p_prime: np.ndarray, age_min: int, age_max: int) -> np.ndarray:
    """``_observed`` averaged over an age range, weighted by how many people are that old."""
    age = np.arange(age_min, age_max) + 0.5
    weights = SAMPLE_WEIGHTS[np.ceil(age).astype(int) - 1]
    return (_observed(age, p_prime) * weights).sum(axis=1) / weights.sum()


def convert_prevalence(prevalence, age_in=(0, 85), age_out=(2, 10)) -> np.ndarray:
    """Restate a prevalence measured over one age range as the prevalence over another.

    Both ranges are half-open, so MAP's "2 to 10" is ``(2, 10)``. The model is inverted by interpolation on a
    fine grid of the equilibrium prevalence rather than root-finding per value, which keeps it vectorised.
    """
    values = np.asarray(prevalence, dtype=float)
    p_prime = np.linspace(0.0, 1.0, 4001)
    at_in, at_out = _over_ages(p_prime, *age_in), _over_ages(p_prime, *age_out)
    fitted = np.interp(values.ravel(), at_in, p_prime)  # at_in rises with p_prime, so this inverts it
    return np.where(np.isfinite(values), np.interp(fitted, p_prime, at_out).reshape(values.shape), np.nan)


def read_geotiff(path: Path, band: str = "data") -> xr.DataArray:
    """One band of a MAP GeoTIFF, with coordinates from its ModelTransformation tag."""
    import tifffile

    with tifffile.TiffFile(path) as handle:
        page = handle.pages[0]
        transform = page.tags["ModelTransformationTag"].value
        values = page.asarray()[..., BANDS[band]].astype(float)
    dx, dy, x0, y0 = transform[0], transform[5], transform[3], transform[7]
    rows, cols = values.shape
    y = y0 + dy * (np.arange(rows) + 0.5)
    x = x0 + dx * (np.arange(cols) + 0.5)
    return xr.DataArray(np.where(values == NODATA, np.nan, values), dims=("y", "x"), coords={"y": y, "x": x})


def year_of(path: Path) -> int | None:
    found = re.search(r"(19|20)\d{2}", path.stem)
    return int(found.group()) if found else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("simulation", type=Path, help="a .nc or .zarr world from simulate_grid.py")
    parser.add_argument("map_dir", type=Path, help="directory of MAP GeoTIFFs named with their year")
    parser.add_argument("--regions", type=Path, required=True, help="admin1 geojson")
    parser.add_argument("--cases", type=Path, help="reported cases csv, to rank the three measures together")
    parser.add_argument("--focus", help="region to report in the summary (default the one with most cases)")
    parser.add_argument("--pattern", default="pfpr_*.tif", help="which rasters to read (default %(default)s)")
    parser.add_argument("--variable", default="prevalence")
    parser.add_argument("--out", type=Path, help="directory for regions.csv")
    args = parser.parse_args(argv)

    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from calibrate_grid import region_of_cells

    sim = xr.open_zarr(args.simulation) if args.simulation.suffix == ".zarr" else xr.open_dataset(args.simulation)
    sim = sim.load()
    tifs = sorted(p for p in args.map_dir.glob(args.pattern) if year_of(p))
    if not tifs:
        raise SystemExit(f"no rasters matching {args.pattern} in {args.map_dir}")
    years = [year_of(p) for p in tifs]
    print(f"MAP rasters: {', '.join(f'{y}' for y in years)}")

    region, names = region_of_cells(sim, args.regions)
    pop = np.nan_to_num(sim["population"].values)
    sim_year = pd.DatetimeIndex(sim["time"].values).year

    # The simulation, as PfPR 2-10, averaged over the years MAP covers.
    overlap = [y for y in years if (sim_year == y).any()]
    if not overlap:
        raise SystemExit(f"the simulation covers {sim_year.min()}-{sim_year.max()}, none of {years}")
    all_age = np.nanmean(sim[args.variable].values[np.isin(sim_year, overlap)], axis=0)
    simulated = convert_prevalence(all_age)

    # MAP, interpolated onto the simulation's cells.
    observed = {b: np.nanmean([rasters.regrid(read_geotiff(p, b), sim["y"].values, sim["x"].values)
                               for p, y in zip(tifs, years) if y in overlap], axis=0)
                for b in ("data", "lci", "uci")}

    reported = {}
    if args.cases:
        cases = pd.read_csv(args.cases)
        cases["year"] = pd.PeriodIndex(cases["time_period"], freq="M").year
        window = cases[cases["year"].isin(overlap)]
        totals = window.groupby("location")["disease_cases"].sum()
        # Population repeats on every row, so summing it counts each year once per month: average instead, and
        # divide the cases by the number of years to get a yearly rate.
        people = window.groupby("location")["population"].mean()
        reported = (1000 * totals / people / window["year"].nunique()).to_dict()

    def weighted(values, mask):
        w = pop[mask] * np.isfinite(values[mask])
        return float(np.nansum(values[mask] * w) / w.sum()) if w.sum() else np.nan

    rows = []
    for r, name in enumerate(names):
        mask = region == r
        row = {"region": name, "sim_pfpr_%": 100 * weighted(simulated, mask),
               "map_pfpr_%": 100 * weighted(observed["data"], mask),
               "map_lci_%": 100 * weighted(observed["lci"], mask),
               "map_uci_%": 100 * weighted(observed["uci"], mask)}
        if reported:
            row["reported_per_1000"] = reported.get(name, np.nan)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("map_pfpr_%", ascending=False)
    table["in_map_ci"] = (table["sim_pfpr_%"] >= table["map_lci_%"]) & (table["sim_pfpr_%"] <= table["map_uci_%"])

    pd.set_option("display.width", 200)
    print()
    print(table.round(2).to_string(index=False))

    # The question this script exists to answer: is one region's excess as large in the survey-based surface,
    # which does not depend on how hard anyone looks for cases, as it is in the routine case counts?
    ranked = "reported_per_1000" if "reported_per_1000" in table else "sim_pfpr_%"
    focus = args.focus or table.loc[table[ranked].idxmax(), "region"]
    print(f"\nhow far {focus} stands above the median region, by each measure:")
    for column, label in (("reported_per_1000", "reported cases"), ("sim_pfpr_%", "simulation PfPR"),
                          ("map_pfpr_%", "MAP PfPR 2-10")):
        if column not in table:
            continue
        values = table[column].dropna()
        here = table.loc[table["region"] == focus, column]
        if here.empty or not np.isfinite(here.iloc[0]):
            continue
        rank = int((values > here.iloc[0]).sum()) + 1
        print(f"  {label:17s} {here.iloc[0]:7.2f}   median {values.median():6.2f}   "
              f"ratio {here.iloc[0] / values.median():6.1f}x   rank {rank} of {len(values)}")
    spread = table["map_uci_%"] - table["map_lci_%"]
    print(f"\nMAP's credible interval spans {spread.min():.1f}-{spread.max():.1f} percentage points per region, "
          f"against a {table['map_pfpr_%'].max() - table['map_pfpr_%'].min():.1f} point spread between its own "
          f"regional means: too little information to separate the regions.")

    both = np.isfinite(simulated) & np.isfinite(observed["data"]) & (pop > 0)
    print(f"\ncell-level correlation over {both.sum()} populated cells: "
          f"r = {np.corrcoef(simulated[both], observed['data'][both])[0, 1]:.3f}")

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out / "regions.csv", index=False)
        print(f"wrote {args.out / 'regions.csv'}")


if __name__ == "__main__":
    main()
