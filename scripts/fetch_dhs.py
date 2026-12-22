"""Fetch regional malaria prevalence from the DHS Program's public indicator API.

The DHS API serves *aggregated* indicators and needs no registration or key, which makes it the quickest source
of an independent prevalence series to check a simulation against: routine case counts depend on how hard a
health system looks for cases, a parasitaemia survey does not. Microdata (cluster-level records, GPS) is a
separate tier that does need an approved account at dhsprogram.com.

Two things to reconcile before the numbers mean anything, both handled here:

* **Age.** DHS tests children 6-59 months; the field's standard, and what ``scripts/compare_map.py`` uses, is the
  parasite rate in 2-10 year olds. ``--as-pfpr`` adds the converted column (Smith et al. 2007).
* **Regions.** The API returns a hierarchy, with the same name at several levels and the pre- and post-2008
  splits side by side (``..Kolda``, ``....Kolda (2010)``). Only the deepest level of each name is kept.

RDT is the default indicator because it is the one most surveys report; microscopy (``ML_PMAL_C_MSY``) is less
sensitive and gives systematically lower values, so do not mix the two in one series.

    uv run --extra grid --group dev python scripts/fetch_dhs.py SN --out ~/Data/CH/dhs_SEN_admin1_malaria.csv
"""

import argparse
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

API = "https://api.dhsprogram.com/rest/dhs/"
RDT, MICROSCOPY = "ML_PMAL_C_RDT", "ML_PMAL_C_MSY"


def get(endpoint: str, **params) -> list[dict]:
    params.setdefault("f", "json")
    params.setdefault("perpage", 2000)
    with urlopen(API + endpoint + "?" + urlencode(params), timeout=120) as response:
        import json
        return json.load(response)["Data"]


def regional(country: str, indicator: str) -> pd.DataFrame:
    """One row per region and survey, keeping only the deepest level of each region name."""
    table = pd.DataFrame(get("data", countryIds=country, indicatorIds=indicator, breakdown="subnational"))
    if table.empty:
        return table
    table["depth"] = table["CharacteristicLabel"].apply(lambda s: len(s) - len(s.lstrip(".")))
    table["region"] = (table["CharacteristicLabel"].str.lstrip(".")
                       .str.replace(r" \(\d{4}\)", "", regex=True).str.strip())
    table = table[table["depth"] >= 2]
    deepest = table.sort_values("depth").groupby(["SurveyId", "region"], as_index=False).last()
    return deepest.rename(columns={"Value": "prevalence_%", "DenominatorUnweighted": "n_children",
                                   "SurveyYear": "year"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("country", help="two-letter DHS country code, e.g. SN for Senegal")
    parser.add_argument("--indicator", default=RDT, help=f"default {RDT} (RDT); {MICROSCOPY} for microscopy")
    parser.add_argument("--survey", help="only this survey id, e.g. SN2017DHS; default every survey with regions")
    parser.add_argument("--as-pfpr", action="store_true", help="add the value converted to PfPR 2-10")
    parser.add_argument("--out", type=Path, help="write a csv here")
    args = parser.parse_args(argv)

    surveys = pd.DataFrame(get("surveys", countryIds=args.country))
    print(f"{args.country}: {len(surveys)} surveys, "
          f"{surveys['SurveyYear'].min()}-{surveys['SurveyYear'].max()}")

    table = regional(args.country, args.indicator)
    if table.empty:
        raise SystemExit(f"the API has no subnational {args.indicator} for {args.country}")
    if args.survey:
        table = table[table["SurveyId"] == args.survey]
        if table.empty:
            raise SystemExit(f"no subnational data for {args.survey}")
    columns = ["SurveyId", "year", "region", "prevalence_%", "n_children"]
    table = table[columns].sort_values(["year", "prevalence_%"], ascending=[True, False])

    if args.as_pfpr:
        sys.path.insert(0, str(Path(__file__).parent))
        from compare_map import convert_prevalence
        table["as_pfpr_2_10_%"] = 100 * convert_prevalence(table["prevalence_%"].values / 100,
                                                           age_in=(0, 5), age_out=(2, 10))
    latest = table[table["year"] == table["year"].max()]
    print(f"\nlatest survey with regions: {latest['SurveyId'].iloc[0]}")
    print(latest.drop(columns=["SurveyId", "year"]).round(2).to_string(index=False))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
        print(f"\nwrote {args.out} ({len(table)} rows, {table['year'].nunique()} surveys)")


if __name__ == "__main__":
    main()
