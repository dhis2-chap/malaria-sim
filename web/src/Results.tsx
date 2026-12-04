import { useMemo, useState } from "react";
import { Area, CartesianGrid, ComposedChart, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Priors, SimulationResult } from "./api";
import { ChartTooltip } from "./ChartTooltip";
import { HowItWorks } from "./HowItWorks";
import { fmt } from "./spec";

interface Variable {
  label: string;
  /** Counts are summed over facilities and can be shown per 1000 people; rates are averaged. */
  count: boolean;
  unit: string;
}

const VARIABLES: Record<string, Variable> = {
  disease_cases: { label: "Reported cases", count: true, unit: "cases" },
  true_expected_reported: { label: "Expected reported cases", count: true, unit: "cases" },
  true_incidence: { label: "Treated clinical cases", count: true, unit: "cases" },
  true_clinical_incidence: { label: "All clinical cases", count: true, unit: "cases" },
  true_prevalence: { label: "Prevalence", count: false, unit: "share infected" },
  true_eir: { label: "EIR", count: false, unit: "infectious bites per person per period" },
  true_habitat: { label: "Larval habitat", count: false, unit: "share of maximum" },
  true_biting_rate: { label: "Biting rate", count: false, unit: "bites per mosquito per day" },
  true_mosquito_mortality: { label: "Mosquito mortality", count: false, unit: "per day" },
  rainfall: { label: "Rainfall", count: false, unit: "mm per period" },
  mean_temperature: { label: "Mean temperature", count: false, unit: "°C" },
  population: { label: "Population", count: true, unit: "people" },
};

const SERIES_COLORS = ["--series-1", "--series-2", "--series-3", "--series-4", "--series-5", "--series-6", "--series-7", "--series-8"];
const color = (i: number) => `var(${SERIES_COLORS[i % SERIES_COLORS.length]})`;

type Matrix = (number | null)[][];

function matrixFor(result: SimulationResult, world: number, name: string): Matrix | undefined {
  return result.worlds[world]?.series[name] ?? result.covariates[name];
}

function quantile(sorted: number[], p: number): number {
  if (!sorted.length) return NaN;
  const i = (sorted.length - 1) * p;
  const lo = Math.floor(i);
  const hi = Math.ceil(i);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
}

export function Results({ result, stale, priors }: { result: SimulationResult; stale: boolean; priors: Priors }) {
  const [view, setViewState] = useState<"outputs" | "how">(window.location.hash === "#how" ? "how" : "outputs");
  const setView = (v: "outputs" | "how") => {
    setViewState(v);
    history.replaceState(null, "", v === "how" ? "#how" : "#");
  };
  const [variable, setVariable] = useState("disease_cases");
  const [perCapita, setPerCapita] = useState(true);
  const [world, setWorld] = useState(0);
  const [facility, setFacility] = useState(0);
  const [hiddenWorlds, setHiddenWorlds] = useState<Set<number>>(new Set());

  const worldIndex = Math.min(world, result.worlds.length - 1);
  const facilityIndex = Math.min(facility, result.locations.length - 1);
  const info = VARIABLES[variable];
  const scaled = info.count && perCapita && variable !== "population";
  const population = result.covariates.population;
  const periods = result.periods;
  const perYear = periods[0]?.includes("-W") ? 365.25 / 7 : 12;

  // Values for one world, per facility and period, optionally per 1000 people.
  const valuesFor = (w: number): Matrix | undefined => {
    const m = matrixFor(result, w, variable);
    if (!m || !scaled) return m;
    return m.map((row, i) => row.map((x, t) => (x === null || !population[i][t] ? null : (1000 * x) / (population[i][t] as number))));
  };

  const unitLabel = scaled ? `${info.unit} per 1000 people` : info.unit;

  return (
    <div className={stale ? "results stale" : "results"}>
      {stale && <div className="stale-note">Priors or settings changed since this run. Press Run to update.</div>}

      <div className="view-switch">
        <div className="segmented" role="tablist">
          <button role="tab" aria-selected={view === "outputs"} className={view === "outputs" ? "active" : ""} onClick={() => setView("outputs")}>Outputs</button>
          <button role="tab" aria-selected={view === "how"} className={view === "how" ? "active" : ""} onClick={() => setView("how")}>How it works</button>
        </div>
        {view === "how" && (
          <>
            <div className="world-picker" role="tablist">
              {result.worlds.map((w, i) => (
                <button key={w.seed} role="tab" aria-selected={i === worldIndex} className={i === worldIndex ? "tab active" : "tab"} onClick={() => setWorld(i)}>
                  <span className="swatch" style={{ background: color(i) }} /> World {w.seed}
                </button>
              ))}
            </div>
            <label className="field inline">
              <span>Facility</span>
              <select value={facilityIndex} onChange={(e) => setFacility(Number(e.target.value))}>
                {result.locations.map((loc, i) => <option key={loc} value={i}>{loc}</option>)}
              </select>
            </label>
          </>
        )}
      </div>

      {view === "how" ? (
        <HowItWorks result={result} world={worldIndex} facility={facilityIndex} priors={priors} onSelectFacility={setFacility} />
      ) : (<>

      <div className="controls-row">
        <label className="field inline">
          <span>Show</span>
          <select value={variable} onChange={(e) => setVariable(e.target.value)}>
            {Object.entries(VARIABLES)
              .filter(([name]) => matrixFor(result, 0, name))
              .map(([name, v]) => (
                <option key={name} value={name}>
                  {v.label}
                </option>
              ))}
          </select>
        </label>
        {info.count && variable !== "population" && (
          <label className="check">
            <input type="checkbox" checked={perCapita} onChange={(e) => setPerCapita(e.target.checked)} /> per 1000 people
          </label>
        )}
        <span className="muted">{unitLabel}</span>
      </div>

      <section className="card">
        <h2>All worlds: {info.count ? "total over" : "average of"} facilities</h2>
        <p className="caption">
          One line per world drawn from the priors (seed in the legend). Click a legend entry to hide it; select a world below to inspect it.
        </p>
        <WorldsChart result={result} valuesFor={valuesFor} count={info.count && !scaled} hidden={hiddenWorlds} selected={worldIndex}
          onToggle={(i) => setHiddenWorlds((s) => { const n = new Set(s); if (n.has(i)) n.delete(i); else n.add(i); return n; })}
          scaled={scaled} />
      </section>

      <div className="world-picker" role="tablist">
        {result.worlds.map((w, i) => (
          <button key={w.seed} role="tab" aria-selected={i === worldIndex} className={i === worldIndex ? "tab active" : "tab"} onClick={() => setWorld(i)}>
            <span className="swatch" style={{ background: color(i) }} /> World {w.seed}
          </button>
        ))}
      </div>

      <div className="grid-2">
        <section className="card">
          <h2>Spread between facilities</h2>
          <p className="caption">Median, 50% and 90% bands over facilities in world {result.worlds[worldIndex].seed}; the dark line is {result.locations[facilityIndex]}.</p>
          <FanChart periods={periods} values={valuesFor(worldIndex)} facility={facilityIndex} />
        </section>
        <section className="card">
          <h2>Facilities</h2>
          <p className="caption">Coloured by the mean over all periods. Click a facility to follow it.</p>
          <FacilityMap result={result} values={valuesFor(worldIndex)} selected={facilityIndex} onSelect={setFacility} unit={unitLabel} />
        </section>
      </div>

      <section className="card">
        <h2>{result.locations[facilityIndex]}</h2>
        <FacilityDetail result={result} world={worldIndex} facility={facilityIndex} />
      </section>

      <div className="grid-2">
        <section className="card">
          <h2>World summaries</h2>
          <WorldStats result={result} perYear={perYear} selected={worldIndex} onSelect={setWorld} />
        </section>
        <section className="card">
          <h2>Parameters drawn in world {result.worlds[worldIndex].seed}</h2>
          <ParamsTable params={result.worlds[worldIndex].params} />
        </section>
      </div>
      </>)}
    </div>
  );
}

function aggregate(values: Matrix, count: boolean, population?: Matrix): (number | null)[] {
  const n = values[0]?.length ?? 0;
  const out: (number | null)[] = [];
  for (let t = 0; t < n; t++) {
    let sum = 0;
    let k = 0;
    let weight = 0;
    for (let i = 0; i < values.length; i++) {
      const x = values[i][t];
      if (x === null) continue;
      if (population) {
        const p = population[i][t] ?? 0;
        sum += x * p;
        weight += p;
      } else sum += x;
      k++;
    }
    out.push(k === 0 ? null : population ? sum / weight : count ? sum : sum / k);
  }
  return out;
}

function WorldsChart({ result, valuesFor, count, hidden, selected, onToggle, scaled }: {
  result: SimulationResult; valuesFor: (w: number) => Matrix | undefined; count: boolean; hidden: Set<number>; selected: number;
  onToggle: (i: number) => void; scaled: boolean;
}) {
  const data = useMemo(() => {
    const lines = result.worlds.map((_, w) => {
      const v = valuesFor(w);
      // Per-capita values are population-weighted, so the line is total cases per 1000 people.
      return v ? aggregate(v, count, scaled ? result.covariates.population : undefined) : [];
    });
    return result.periods.map((period, t) => {
      const row: Record<string, number | string | null> = { period };
      lines.forEach((line, w) => (row[`w${w}`] = line[t]));
      return row;
    });
  }, [result, valuesFor, count, scaled]);
  return (
    <ResponsiveContainer width="100%" height={280}>
      <LineChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
        <CartesianGrid vertical={false} stroke="var(--grid)" />
        <XAxis dataKey="period" tick={{ fontSize: 11, fill: "var(--muted)" }} minTickGap={40} stroke="var(--baseline)" />
        <YAxis tick={{ fontSize: 11, fill: "var(--muted)" }} tickFormatter={(x) => fmt(x, 2)} width={56} stroke="var(--baseline)" />
        <Tooltip content={<ChartTooltip />} />
        <Legend onClick={(e) => onToggle(Number(String(e.dataKey).slice(1)))} wrapperStyle={{ fontSize: 12, cursor: "pointer" }} />
        {result.worlds.map((w, i) => (
          <Line key={w.seed} dataKey={`w${i}`} name={`World ${w.seed}`} stroke={color(i)} dot={false} isAnimationActive={false}
            strokeWidth={i === selected ? 2.5 : 1.5} strokeOpacity={i === selected ? 1 : 0.75} hide={hidden.has(i)} connectNulls={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

function FanChart({ periods, values, facility }: { periods: string[]; values?: Matrix; facility: number }) {
  const data = useMemo(() => {
    if (!values) return [];
    return periods.map((period, t) => {
      const column = values.map((row) => row[t]).filter((x): x is number => x !== null).sort((a, b) => a - b);
      return {
        period,
        band90: [quantile(column, 0.05), quantile(column, 0.95)],
        band50: [quantile(column, 0.25), quantile(column, 0.75)],
        median: quantile(column, 0.5),
        facility: values[facility]?.[t] ?? null,
      };
    });
  }, [periods, values, facility]);
  return (
    <ResponsiveContainer width="100%" height={260}>
      <ComposedChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
        <CartesianGrid vertical={false} stroke="var(--grid)" />
        <XAxis dataKey="period" tick={{ fontSize: 11, fill: "var(--muted)" }} minTickGap={40} stroke="var(--baseline)" />
        <YAxis tick={{ fontSize: 11, fill: "var(--muted)" }} tickFormatter={(x) => fmt(x, 2)} width={56} stroke="var(--baseline)" />
        <Tooltip content={<ChartTooltip />} />
        <Area dataKey="band90" name="90% of facilities" stroke="none" fill="var(--series-1)" fillOpacity={0.15} isAnimationActive={false} />
        <Area dataKey="band50" name="50% of facilities" stroke="none" fill="var(--series-1)" fillOpacity={0.3} isAnimationActive={false} />
        <Line dataKey="median" name="Median facility" stroke="var(--series-1)" strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line dataKey="facility" name="Selected facility" stroke="var(--text-primary)" strokeWidth={1.5} dot={false} isAnimationActive={false} connectNulls={false} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

// Sequential blue ramp from low to high; defined in styles.css so low values recede into the surface in both themes.
const RAMP = [0, 1, 2, 3, 4, 5].map((i) => `var(--ramp-${i})`);

function FacilityMap({ result, values, selected, onSelect, unit }: {
  result: SimulationResult; values?: Matrix; selected: number; onSelect: (i: number) => void; unit: string;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const means = useMemo(
    () => (values ?? []).map((row) => { const xs = row.filter((x): x is number => x !== null); return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN; }),
    [values],
  );
  const finite = means.filter(Number.isFinite).sort((a, b) => a - b);
  const breaks = RAMP.slice(1).map((_, i) => quantile(finite, (i + 1) / RAMP.length));
  const colorOf = (x: number) => (Number.isFinite(x) ? RAMP[breaks.filter((b) => x > b).length] : "var(--grid)");

  const lats = result.coords.map((c) => c[0]);
  const lons = result.coords.map((c) => c[1]);
  const [minLat, maxLat, minLon, maxLon] = [Math.min(...lats), Math.max(...lats), Math.min(...lons), Math.max(...lons)];
  const W = 420;
  const pad = 16;
  const spanLon = Math.max(maxLon - minLon, 0.01);
  const spanLat = Math.max(maxLat - minLat, 0.01);
  const H = Math.min(320, Math.max(180, (W * spanLat) / spanLon));
  const scale = Math.min((W - 2 * pad) / spanLon, (H - 2 * pad) / spanLat);
  const x = (lon: number) => pad + (lon - minLon) * scale + (W - 2 * pad - spanLon * scale) / 2;
  const y = (lat: number) => H - pad - (lat - minLat) * scale - (H - 2 * pad - spanLat * scale) / 2;
  const shown = hover ?? selected;

  return (
    <div className="map">
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Map of facilities coloured by mean value">
        {result.coords.map(([lat, lon], i) => (
          <circle key={i} cx={x(lon)} cy={y(lat)} r={i === selected ? 7 : 5} fill={colorOf(means[i])}
            stroke={i === selected ? "var(--text-primary)" : "var(--surface-1)"} strokeWidth={2} style={{ cursor: "pointer" }}
            onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} onClick={() => onSelect(i)}>
            <title>{`${result.locations[i]}: ${fmt(means[i])}`}</title>
          </circle>
        ))}
      </svg>
      <div className="map-legend">
        <span>{fmt(finite[0])}</span>
        {RAMP.map((c) => (<span key={c} className="ramp-step" style={{ background: c }} />))}
        <span>{fmt(finite[finite.length - 1])}</span>
      </div>
      <p className="caption">
        <b>{result.locations[shown]}</b> ({result.coords[shown][0].toFixed(2)}°, {result.coords[shown][1].toFixed(2)}°): mean {fmt(means[shown])} {unit}
      </p>
    </div>
  );
}

function FacilityDetail({ result, world, facility }: { result: SimulationResult; world: number; facility: number }) {
  const w = result.worlds[world];
  const get = (name: string, t: number) => (w.series[name] ?? result.covariates[name])?.[facility]?.[t] ?? null;
  const data = result.periods.map((period, t) => ({
    period,
    reported: get("disease_cases", t),
    expected: get("true_expected_reported", t),
    treated: get("true_incidence", t),
    prevalence: get("true_prevalence", t),
    eir: get("true_eir", t),
    rainfall: get("rainfall", t),
    temperature: get("mean_temperature", t),
  }));
  const missing = data.filter((d) => d.reported === null).length;
  const axis = { tick: { fontSize: 11, fill: "var(--muted)" }, stroke: "var(--baseline)" };
  const small = (title: string, lines: { key: string; name: string; color: string }[], height = 140) => (
    <div className="small-multiple">
      <h3>{title}</h3>
      <ResponsiveContainer width="100%" height={height}>
        <LineChart data={data} syncId="facility" margin={{ top: 4, right: 16, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--grid)" />
          <XAxis dataKey="period" {...axis} minTickGap={40} />
          <YAxis {...axis} width={56} tickFormatter={(x) => fmt(x, 2)} />
          <Tooltip content={<ChartTooltip />} />
          {lines.map((l) => (
            <Line key={l.key} dataKey={l.key} name={l.name} stroke={l.color} dot={false} strokeWidth={l.key === "expected" ? 1.5 : 2}
              strokeDasharray={l.key === "expected" ? "4 3" : undefined} isAnimationActive={false} connectNulls={false} />
          ))}
          {lines.length > 1 && <Legend wrapperStyle={{ fontSize: 12 }} />}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
  return (
    <div className="facility-detail">
      <p className="caption">
        Population {fmt(result.covariates.population[facility][0])} at the start. {missing} of {data.length} periods not reported (gaps in the line).
      </p>
      {small("Cases", [
        { key: "treated", name: "Treated clinical (true)", color: "var(--series-3)" },
        { key: "expected", name: "Expected reported", color: "var(--series-2)" },
        { key: "reported", name: "Reported", color: "var(--series-1)" },
      ], 200)}
      <div className="grid-2 tight">
        {small("Prevalence", [{ key: "prevalence", name: "Prevalence", color: "var(--series-1)" }])}
        {small("EIR (infectious bites per person per period)", [{ key: "eir", name: "EIR", color: "var(--series-1)" }])}
        {small("Rainfall (mm)", [{ key: "rainfall", name: "Rainfall", color: "var(--series-1)" }])}
        {small("Mean temperature (°C)", [{ key: "temperature", name: "Temperature", color: "var(--series-1)" }])}
      </div>
    </div>
  );
}

function WorldStats({ result, perYear, selected, onSelect }: { result: SimulationResult; perYear: number; selected: number; onSelect: (i: number) => void }) {
  const pop = result.covariates.population;
  const rows = result.worlds.map((w) => {
    let treated = 0, people = 0, prev = 0, eir = 0, n = 0, reported = 0, zeros = 0, cells = 0;
    w.series.true_incidence.forEach((row, i) =>
      row.forEach((x, t) => {
        treated += x ?? 0;
        people += (pop[i][t] as number) ?? 0;
        prev += w.series.true_prevalence[i][t] ?? 0;
        eir += w.series.true_eir[i][t] ?? 0;
        n++;
        const c = w.series.disease_cases[i][t];
        cells++;
        if (c !== null) {
          reported++;
          if (c === 0) zeros++;
        }
      }),
    );
    return {
      seed: w.seed,
      incidence: (1000 * treated * perYear) / people,
      prevalence: prev / n,
      eir: (eir / n) * perYear,
      completeness: reported / cells,
      zeros: reported ? zeros / reported : NaN,
    };
  });
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>World</th>
            <th title="Treated clinical cases per 1000 people per year">Cases / 1000 / yr</th>
            <th>Prevalence</th>
            <th title="Infectious bites per person per year">EIR / yr</th>
            <th title="Share of facility-periods reported">Reported</th>
            <th title="Share of reported values that are zero">Zeros</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.seed} className={i === selected ? "selected" : ""} onClick={() => onSelect(i)}>
              <td><span className="swatch" style={{ background: color(i) }} /> {r.seed}</td>
              <td>{fmt(r.incidence)}</td>
              <td>{(r.prevalence * 100).toFixed(1)}%</td>
              <td>{fmt(r.eir)}</td>
              <td>{(r.completeness * 100).toFixed(0)}%</td>
              <td>{Number.isFinite(r.zeros) ? `${(r.zeros * 100).toFixed(0)}%` : "–"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ParamsTable({ params }: { params: SimulationResult["worlds"][number]["params"] }) {
  const [query, setQuery] = useState("");
  const rows = params.filter((p) => p.name.toLowerCase().includes(query.toLowerCase()));
  return (
    <>
      <input type="search" placeholder="Filter…" value={query} onChange={(e) => setQuery(e.target.value)} className="table-filter" />
      <p className="caption">Only parameters drawn from a distribution appear here; fixed values are as set.</p>
      <div className="table-wrap scroll">
        <table>
          <thead>
            <tr><th>Parameter</th><th>Value</th><th>Facility range</th></tr>
          </thead>
          <tbody>
            {rows.map((p) => (
              <tr key={p.name}>
                <td className="mono">{p.name}</td>
                <td>{fmt(p.value ?? p.median)}{p.median !== undefined && <span className="muted"> (median)</span>}</td>
                <td>{p.min !== undefined ? `${fmt(p.min)} – ${fmt(p.max)}` : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
