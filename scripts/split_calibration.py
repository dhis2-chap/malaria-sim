"""Split a dataset into a calibration part and a test part holding the last periods.

Writes ``<name>_calibration.csv`` and ``<name>_test.csv`` next to the input. The default test part is the last
year: 52 periods of weekly data, 12 of monthly data.
"""

import argparse
from pathlib import Path

import pandas as pd

from malaria_sim.context import periods_per_year


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="CSV with location and time_period")
    parser.add_argument("--test-periods", type=int, help="periods in the test part; default one year")
    args = parser.parse_args()

    df = pd.read_csv(args.data, dtype={"location": str, "time_period": str})
    periods = sorted(df["time_period"].unique())
    n_test = args.test_periods or int(periods_per_year(periods[0]))
    if not 0 < n_test < len(periods):
        raise SystemExit(f"cannot hold out {n_test} of {len(periods)} periods")
    first_test = periods[-n_test]
    for name, part in (("calibration", df[df["time_period"] < first_test]), ("test", df[df["time_period"] >= first_test])):
        path = args.data.with_name(f"{args.data.stem}_{name}.csv")
        part.to_csv(path, index=False)
        print(f"{name}: {part['time_period'].min()} to {part['time_period'].max()}, "
              f"{part['time_period'].nunique()} periods, {len(part)} rows -> {path}")


if __name__ == "__main__":
    main()
