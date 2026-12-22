"""Fetch the gridded habitat, intervention and access covariates from the Malaria Atlas Project.

MAP serves its layers over WCS 2.0.1 with ``subset`` on Lat and Long, so each is clipped to the area wanted
before it is sent: a country-sized box of a 1 km layer is a couple of megabytes, not the global grid.

    uv run --extra grid python scripts/fetch_covariates.py ~/Data/CH/map-covariates \\
        --bbox -17.7 12.2 -11.3 16.9 --layers habitat access interventions

Writes one GeoTIFF per layer, named by the key in ``LAYERS``, and ``manifest.csv`` recording what each came
from. Nothing is standardised or regridded here; ``build_covariates.py`` does that against a simulation grid.

The layers are chosen to replace a fitted per-region habitat multiplier with covariates that predict habitat
everywhere, so the regional pattern is a consequence of the model rather than a free number per region:

- **vector species** (``gambiae``, ``arabiensis``, ``funestus``, ``melas``) say which mosquitoes a place can
  support, which is an ecological statement rainfall cannot make. ``melas`` is the brackish-water species of
  West African mangrove and tidal creeks, and it is a far poorer vector than ``gambiae`` s.s.; it is the
  obvious candidate for why the wet Casamance estuary reports a fraction of the cases its rainfall suggests;
- **travel time to healthcare** and **housing quality** are the access and exposure covariates, and the first
  is the honest home for the detection differences that otherwise land in a habitat term;
- **ITN use, ITN access and IRS coverage** are gridded yearly surfaces (Bertozzi-Villa et al. 2021), finer than
  the regional DHS numbers and already a time series.
"""

import argparse
import csv
import urllib.parse
import urllib.request
from pathlib import Path

OWS = "https://data.malariaatlas.org/geoserver/{workspace}/ows"

# key -> (workspace, coverage id, group, yearly). The Explorer layers are single surfaces for the year in their
# name and reject a time subset with a 404; the Interventions ones are yearly series and take the year asked for.
LAYERS = {
    "gambiae": ("Explorer", "Explorer__2017_Anopheles_gambiae.Mean_Decompressed", "habitat", False),
    "gambiae_complex": ("Explorer", "Explorer__2017_Anopheles_gambiae_complex.Mean_Decompressed", "habitat", False),
    "arabiensis": ("Explorer", "Explorer__2010_Anopheles_arabiensis", "habitat", False),
    "funestus": ("Explorer", "Explorer__2017_Anopheles_funestus_group.Mean_Decompressed", "habitat", False),
    "melas": ("Explorer", "Explorer__2010_Anopheles_melas", "habitat", False),
    "travel_time": ("Explorer", "Explorer__2020_motorized_travel_time_to_healthcare", "access", False),
    "walking_time": ("Explorer", "Explorer__2020_walking_only_travel_time_to_healthcare", "access", False),
    "housing": ("Explorer", "Explorer__2019_Nature_Africa_Housing_2015", "access", False),
    "itn_use": ("Interventions", "Interventions__202608_Africa_Insecticide_Treated_Net_Use", "interventions", True),
    "itn_access": ("Interventions", "Interventions__202608_Africa_Insecticide_Treated_Net_Access", "interventions", True),
    "irs": ("Interventions", "Interventions__202608_Africa_IRS_Coverage", "interventions", True),
    "effective_treatment": ("Interventions", "Interventions__202608_Global_Antimalarial_Effective_Treatment", "access", True),
}


def url_for(workspace: str, coverage: str, bbox: tuple[float, float, float, float], year: int | None) -> str:
    west, south, east, north = bbox
    query = [("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"), ("format", "image/tiff"),
             ("coverageId", coverage), ("subset", f"Lat({south},{north})"), ("subset", f"Long({west},{east})")]
    if year is not None:
        query.append(("subset", f'time("{year}-01-01T00:00:00.000Z")'))
    return OWS.format(workspace=workspace) + "?" + urllib.parse.urlencode(query)


def fetch(url: str, out: Path, timeout: float) -> int:
    """Download ``url`` to ``out``, returning its size in bytes. A GeoServer error comes back as XML with a 200,
    so the first bytes are checked for a TIFF magic number rather than trusting the status."""
    with urllib.request.urlopen(url, timeout=timeout) as response:
        body = response.read()
    if body[:2] not in (b"II", b"MM"):
        raise RuntimeError(f"{out.name}: not a TIFF, the service said:\n{body[:600].decode('utf-8', 'replace')}")
    out.write_bytes(body)
    return len(body)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="directory to write the GeoTIFFs and manifest.csv into")
    parser.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--layers", nargs="*", default=["habitat"],
                        help="groups (habitat, access, interventions) or keys of LAYERS; default habitat")
    parser.add_argument("--year", type=int, default=2020, help="year for the layers that have a time axis")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--dry-run", action="store_true", help="print what would be fetched and stop")
    args = parser.parse_args(argv)

    groups = {group for _, _, group, _ in LAYERS.values()}
    wanted = [key for key, (_, _, group, _) in LAYERS.items()
              if key in args.layers or group in args.layers or "all" in args.layers]
    unknown = [name for name in args.layers if name not in LAYERS and name not in groups and name != "all"]
    if unknown:
        raise SystemExit(f"unknown layers {unknown}; choose from {sorted(LAYERS)} or {sorted(groups)}")
    if not wanted:
        raise SystemExit("no layers selected")

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in wanted:
        workspace, coverage, group, yearly = LAYERS[key]
        url = url_for(workspace, coverage, tuple(args.bbox), args.year if yearly else None)
        path = args.out / f"{key}.tif"
        if args.dry_run:
            print(f"{key:20} {coverage}")
            continue
        size = fetch(url, path, args.timeout)
        print(f"{key:20} {size / 1e6:6.2f} MB  {coverage}", flush=True)
        rows.append({"key": key, "group": group, "coverage": coverage, "bytes": size, "url": url})
    if rows:
        with (args.out / "manifest.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["key", "group", "coverage", "bytes", "url"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n{len(rows)} layers, {sum(r['bytes'] for r in rows) / 1e6:.1f} MB, in {args.out}")


if __name__ == "__main__":
    main()
