// "How it works": the simulation's pipeline, module by module, drawn from the current run.
// Formulas mirror malaria_sim/modules/*.py; where a quantity is not an output (the water pool, the thermal
// curves over a temperature range), it is recomputed here from the same parameters.
import { useMemo, useState } from "react";
import {
  CartesianGrid, ComposedChart, Legend, Line, LineChart, ReferenceArea, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart,
  Tooltip, XAxis, YAxis, ZAxis, Bar, BarChart,
} from "recharts";
import type { Priors, SimulationResult } from "./api";
import { central, fmt, isVarying } from "./spec";
import { ChartTooltip } from "./ChartTooltip";

interface Props {
  result: SimulationResult;
  world: number;
  facility: number;
  priors: Priors;
  onSelectFacility: (i: number) => void;
}

const axis = { tick: { fontSize: 11, fill: "var(--muted)" }, stroke: "var(--baseline)" };
const LOG_TICKS = [0.01, 0.1, 1, 10, 100, 1000, 10000, 100000];
const logTicks = (lo: number, hi: number) => LOG_TICKS.filter((t) => t >= lo && t <= hi);
const perYearOf = (periods: string[]) => (periods[0]?.includes("-W") ? 365.25 / 7 : 12);

/** A parameter's value in the selected world: drawn if it was drawn, otherwise the (central) prior value. */
function useParam(result: SimulationResult, world: number, priors: Priors) {
  return useMemo(() => {
    const drawn = new Map(result.worlds[world].params.map((p) => [p.name, p.value ?? p.median ?? NaN]));
    return (module: string, name: string): number => {
      const site = `${module}.${name}`;
      if (drawn.has(site)) return drawn.get(site)!;
      if (drawn.has(`${site}.value`)) return drawn.get(`${site}.value`)!;
      const spec = priors[module]?.[name];
      return central(isVarying(spec) ? spec.value : spec ?? 0);
    };
  }, [result, world, priors]);
}

export function HowItWorks({ result, world, facility, priors, onSelectFacility }: Props) {
  const param = useParam(result, world, priors);
  const go = (id: string) => document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  return (
    <div className="how">
      <section className="card">
        <h2>The pipeline</h2>
        <p className="caption">
          Each module takes named arrays from the ones before it and adds its own, with its own priors. Click a module to jump to it. Everything below is
          world {result.worlds[world].seed} and <b>{result.locations[facility]}</b>; pick another facility on the map in the Outputs view or in the reporting grid.
        </p>
        <PipelineDiagram onSelect={go} />
      </section>

      <section className="card" id="how-climate">
        <h2>1 · Climate: temperature sets the mosquito and parasite traits</h2>
        <p className="caption">
          Thermal performance curves (Mordecai et al. 2013) with this world's parameters. The shaded band is the range of monthly temperatures across all
          facilities in the run, the line this facility's mean. The last panel combines them into the relative suitability for transmission, √(a² bc e^(−μ/PDR) EFD
          p<sub>EA</sub> MDR / μ³), scaled to its maximum.
        </p>
        <ThermalCurves result={result} facility={facility} param={param} />
      </section>

      <section className="card">
        <h2>1 · Climate: rainfall fills a pool that becomes larval habitat</h2>
        <p className="caption">
          Daily rain fills a pool of standing water that drains with a time constant of {fmt(param("climate", "water_memory_days"))} days. Habitat is a permanent share
          ({fmt(param("climate", "permanent_habitat"))}) plus a share that saturates as the pool grows (half at {fmt(param("climate", "habitat_half_saturation_mm"))} mm).
          {param("climate", "flushing") > 0 && " Very heavy rain flushes larvae out, so those periods fall below the curve."}
        </p>
        <RainToHabitat result={result} world={world} facility={facility} param={param} />
      </section>

      <section className="card" id="how-interventions">
        <h2>2 · Interventions: multipliers on biting, mosquito deaths and infection</h2>
        <Interventions result={result} world={world} facility={facility} />
      </section>

      <section className="card" id="how-dynamics">
        <h2>3 · Transmission between people and mosquitoes</h2>
        <p className="caption">
          Compartments are shares of the catchment population, stepped about daily. Values on the arrows are this world's (typical) parameters.
        </p>
        <CompartmentDiagram param={param} />
        <h3>From habitat to cases at {result.locations[facility]}</h3>
        <p className="caption">Each step lags and smooths the one above it: mosquitoes need time to emerge and incubate the parasite, people to develop disease.</p>
        <CausalChain result={result} world={world} facility={facility} />
        <h3>Immunity makes cases level off as transmission rises</h3>
        <p className="caption">
          Every facility in every world, one dot each. Prevalence keeps rising with the entomological inoculation rate, but clinical cases level off because people
          with repeated infections gain clinical immunity. Below a threshold, local transmission dies out and only imported cases remain.
        </p>
        <ImmunityScatter result={result} world={world} />
      </section>

      <section className="card" id="how-reporting">
        <h2>4 · Reporting: which cases reach the data</h2>
        <ReportingFunnel result={result} world={world} />
        <h3>Which facility-periods were reported</h3>
        <p className="caption">Gaps are random misses, outages that last months, and facilities that start reporting late. Click a row to select that facility.</p>
        <ReportingGrid result={result} world={world} facility={facility} onSelect={onSelectFacility} />
      </section>

      <section className="card" id="how-noise">
        <h2>5 · Noise: counts around the expected value</h2>
        <p className="caption">
          Reported counts are negative binomial around the expected reported cases (dispersion {fmt(param("noise", "dispersion"))}; smaller is noisier), with
          occasional data-entry outliers multiplied by {fmt(param("noise", "outlier_factor"))}. Each dot is a reported facility-period of world {result.worlds[world].seed};
          the line is observed = expected.
        </p>
        <NoiseScatter result={result} world={world} />
      </section>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Pipeline diagram

const NODES = [
  { id: "inputs", label: "Covariates", sub: "rain · temperature · people", x: 4, y: 70, target: "" },
  { id: "climate", label: "climate", sub: "thermal curves · water", x: 220, y: 10, target: "how-climate" },
  { id: "interventions", label: "interventions", sub: "nets · spraying · SMC", x: 220, y: 130, target: "how-interventions" },
  { id: "dynamics", label: "dynamics", sub: "mosquitoes ⇄ people", x: 480, y: 70, target: "how-dynamics" },
  { id: "reporting", label: "reporting", sub: "recording · gaps", x: 720, y: 70, target: "how-reporting" },
  { id: "noise", label: "noise", sub: "negative binomial", x: 960, y: 70, target: "how-noise" },
];
const NODE_W = 150;
const NODE_H = 56;

function PipelineDiagram({ onSelect }: { onSelect: (id: string) => void }) {
  const node = (id: string) => NODES.find((n) => n.id === id)!;
  const edge = (from: string, to: string, label: string, labelDy = -6) => {
    const a = node(from);
    const b = node(to);
    const x1 = a.x + NODE_W;
    const y1 = a.y + NODE_H / 2;
    const x2 = b.x - 4;
    const y2 = b.y + NODE_H / 2;
    const mx = (x1 + x2) / 2;
    return (
      <g key={`${from}-${to}`}>
        <path d={`M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`} className="edge" markerEnd="url(#arrow)" />
        <text x={mx} y={(y1 + y2) / 2 + labelDy} className="edge-label" textAnchor="middle">
          {label}
        </text>
      </g>
    );
  };
  return (
    <div className="diagram-wrap">
      <svg viewBox="0 0 1114 210" className="diagram" role="img" aria-label="Pipeline: covariates feed climate and interventions, then dynamics, reporting and noise">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" className="arrowhead" />
          </marker>
        </defs>
        {edge("inputs", "climate", "")}
        {edge("inputs", "interventions", "")}
        {edge("climate", "dynamics", "traits, habitat")}
        {edge("interventions", "dynamics", "multipliers", 18)}
        {edge("dynamics", "reporting", "incidence")}
        {edge("reporting", "noise", "expected")}
        {NODES.map((n) => (
          <g key={n.id} className={n.target ? "node clickable" : "node"} onClick={() => n.target && onSelect(n.target)}>
            <rect x={n.x} y={n.y} width={NODE_W} height={NODE_H} rx={8} />
            <text x={n.x + NODE_W / 2} y={n.y + 24} textAnchor="middle" className="node-label">
              {n.label}
            </text>
            <text x={n.x + NODE_W / 2} y={n.y + 42} textAnchor="middle" className="node-sub">
              {n.sub}
            </text>
          </g>
        ))}
        <text x={1035} y={146} textAnchor="middle" className="edge-label">
          ↓ disease_cases
        </text>
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Climate

const briere = (t: number, c: number, lo: number, hi: number) => (t > lo && t < hi ? c * t * (t - lo) * Math.sqrt(hi - t) : 0);
const quadratic = (t: number, c: number, lo: number, hi: number) => (t > lo && t < hi ? c * (t - lo) * (hi - t) : 0);
const clip = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

type ParamFn = (module: string, name: string) => number;

function ThermalCurves({ result, facility, param }: { result: SimulationResult; facility: number; param: ParamFn }) {
  const temps = result.covariates.mean_temperature.flat().filter((x): x is number => x !== null);
  const [tLo, tHi] = [Math.min(...temps), Math.max(...temps)];
  const own = result.covariates.mean_temperature[facility].filter((x): x is number => x !== null);
  const ownMean = own.reduce((a, b) => a + b, 0) / own.length;

  const data = useMemo(() => {
    const p = (name: string) => param("climate", name);
    const curve = (kind: typeof briere, trait: string, t: number) => kind(t, p(`${trait}_c`), p(`${trait}_tmin`), p(`${trait}_tmax`));
    const b = param("dynamics", "mosquito_to_human");
    const rows = [];
    for (let t = 10; t <= 40.001; t += 0.25) {
      const a = curve(briere, "biting", t);
      const efd = curve(quadratic, "egg", t);
      const pea = clip(curve(quadratic, "larval_survival", t), 0, 1);
      const mdr = curve(briere, "larval_development", t);
      const pdr = curve(briere, "parasite_development", t);
      const c = clip(curve(quadratic, "vector_competence", t), 0, 1);
      const survival = clip(p("adult_survival_q2") * t * t + p("adult_survival_q1") * t + p("adult_survival_q0"), 0.01, 0.99);
      const mu = -Math.log(survival);
      const r0 = pdr > 0 ? Math.sqrt((a * a * b * c * Math.exp(-mu / pdr) * efd * pea * mdr) / mu ** 3) : 0;
      rows.push({ t: Number(t.toFixed(2)), a, efd, pea, mdr, pdr, c, mu, r0 });
    }
    const max = Math.max(...rows.map((r) => r.r0)) || 1;
    rows.forEach((r) => (r.r0 /= max));
    return rows;
  }, [param]);

  const optimum = data.reduce((best, r) => (r.r0 > best.r0 ? r : best), data[0]);
  const panels: { key: keyof (typeof data)[number]; title: string }[] = [
    { key: "a", title: "Biting rate a (per day)" },
    { key: "efd", title: "Eggs per female per day (EFD)" },
    { key: "pea", title: "Egg-to-adult survival (pEA)" },
    { key: "mdr", title: "Larval development (MDR, 1/days)" },
    { key: "pdr", title: "Parasite development (PDR, 1/days)" },
    { key: "c", title: "Vector competence c" },
    { key: "mu", title: "Mosquito mortality μ (per day)" },
    { key: "r0", title: `Relative suitability (peak ${fmt(optimum.t)} °C)` },
  ];
  return (
    <div className="grid-4">
      {panels.map(({ key, title }) => (
        <div key={key} className="small-multiple">
          <h3>{title}</h3>
          <ResponsiveContainer width="100%" height={130}>
            <LineChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
              <CartesianGrid vertical={false} stroke="var(--grid)" />
              <ReferenceArea x1={tLo} x2={tHi} fill="var(--series-1)" fillOpacity={0.1} stroke="none" />
              <XAxis dataKey="t" type="number" domain={[10, 40]} ticks={[10, 20, 30, 40]} {...axis} unit="°" />
              <YAxis {...axis} width={44} tickFormatter={(x) => fmt(x, 2)} domain={key === "mu" ? [0, (dmax: number) => Math.min(dmax, 1)] : [0, "auto"]}
                allowDataOverflow={key === "mu"} />
              <ReferenceLine x={ownMean} stroke="var(--text-secondary)" strokeDasharray="3 3" />
              <Tooltip content={<ChartTooltip labelFormatter={(t) => `${t} °C`} />} />
              <Line dataKey={key} name={title.split(" (")[0]} stroke={key === "r0" ? "var(--series-2)" : "var(--series-1)"} strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      ))}
    </div>
  );
}

function periodDays(period: string): number {
  if (period.includes("-W")) return 7;
  const [y, m] = period.split("-").map(Number);
  return new Date(Date.UTC(y, m, 0)).getUTCDate();
}

function RainToHabitat({ result, world, facility, param }: { result: SimulationResult; world: number; facility: number; param: ParamFn }) {
  const memory = param("climate", "water_memory_days");
  const half = param("climate", "habitat_half_saturation_mm");
  const permanent = param("climate", "permanent_habitat");
  const perYear = perYearOf(result.periods);
  const rows = useMemo(() => {
    const rain = result.covariates.rainfall[facility];
    const days = result.periods.map(periodDays);
    const perDay = rain.map((r, t) => (r ?? 0) / days[t]);
    const firstYear = Math.max(1, Math.round(perYear));
    let water = (perDay.slice(0, firstYear).reduce((a, b) => a + b, 0) / Math.min(firstYear, perDay.length)) * memory;
    const habitat = result.worlds[world].series.true_habitat?.[facility] ?? [];
    return result.periods.map((period, t) => {
      const keep = Math.exp(-days[t] / memory);
      water = water * keep + perDay[t] * memory * (1 - keep);
      return { period, rainfall: rain[t], pool: water, habitat: habitat[t] };
    });
  }, [result, world, facility, memory, perYear]);

  const maxPool = Math.max(...rows.map((r) => r.pool), half * 2);
  const curve = useMemo(
    () => Array.from({ length: 60 }, (_, i) => { const pool = (maxPool * 1.05 * i) / 59; return { pool, curve: permanent + ((1 - permanent) * pool) / (pool + half) }; }),
    [maxPool, permanent, half],
  );

  const small = (key: "rainfall" | "pool" | "habitat", title: string, bar = false) => (
    <div className="small-multiple">
      <h3>{title}</h3>
      <ResponsiveContainer width="100%" height={110}>
        {bar ? (
          <BarChart data={rows} syncId="rain" margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--grid)" />
            <XAxis dataKey="period" {...axis} minTickGap={40} />
            <YAxis {...axis} width={44} tickFormatter={(x) => fmt(x, 2)} />
            <Tooltip content={<ChartTooltip />} cursor={{ fill: "var(--surface-2)" }} />
            <Bar dataKey={key} name="Rainfall (mm)" fill="var(--series-1)" radius={[2, 2, 0, 0]} isAnimationActive={false} />
          </BarChart>
        ) : (
          <LineChart data={rows} syncId="rain" margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--grid)" />
            <XAxis dataKey="period" {...axis} minTickGap={40} />
            <YAxis {...axis} width={44} tickFormatter={(x) => fmt(x, 2)} domain={key === "habitat" ? [0, 1] : [0, "auto"]} />
            <Tooltip content={<ChartTooltip />} />
            <Line dataKey={key} name={key === "pool" ? "Water pool (mm)" : "Habitat"} stroke="var(--series-1)" strokeWidth={2} dot={false} isAnimationActive={false} />
          </LineChart>
        )}
      </ResponsiveContainer>
    </div>
  );

  return (
    <div className="grid-2">
      <div>
        {small("rainfall", "Rainfall per period (mm)", true)}
        {small("pool", "Standing water (mm, recomputed)")}
        {small("habitat", "Larval habitat (share of maximum)")}
      </div>
      <div className="small-multiple">
        <h3>Habitat against standing water</h3>
        <ResponsiveContainer width="100%" height={330}>
          <ComposedChart margin={{ top: 4, right: 8, bottom: 16, left: 0 }}>
            <CartesianGrid stroke="var(--grid)" />
            <XAxis dataKey="pool" type="number" {...axis} domain={[0, "dataMax"]} tickFormatter={(x) => fmt(x, 2)}
              label={{ value: "standing water (mm)", position: "insideBottom", offset: -8, fontSize: 11, fill: "var(--muted)" }} />
            <YAxis dataKey="habitat" type="number" {...axis} width={44} domain={[0, 1]} />
            <ReferenceLine x={half} stroke="var(--muted)" strokeDasharray="3 3" label={{ value: "half saturation", fontSize: 10, fill: "var(--muted)", position: "insideTopRight" }} />
            <Tooltip content={<ChartTooltip />} />
            <Line data={curve} dataKey="curve" name="Model curve" stroke="var(--text-secondary)" strokeWidth={1.5} dot={false} isAnimationActive={false} />
            <Scatter data={rows} dataKey="habitat" name="Periods" fill="var(--series-1)" isAnimationActive={false} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Interventions

function Interventions({ result, world, facility }: { result: SimulationResult; world: number; facility: number }) {
  const s = result.worlds[world].series;
  const rows = result.periods.map((period, t) => ({
    period,
    biting: s.true_biting_multiplier?.[facility][t],
    mortality: s.true_mosquito_mortality_multiplier?.[facility][t],
    protection: s.true_infection_protection?.[facility][t],
    irs: s.true_irs_effect?.[facility][t],
  }));
  const inWorld = (name: string, neutral: number) => s[name]?.some((row) => row.some((x) => x !== null && Math.abs(x - neutral) > 1e-6));
  const any = inWorld("true_biting_multiplier", 1) || inWorld("true_mosquito_mortality_multiplier", 1) || inWorld("true_infection_protection", 0);
  const sprayed = s.true_irs_effect?.filter((row) => row.some((x) => (x ?? 0) > 0)).length ?? 0;
  if (!any)
    return (
      <p className="caption">
        No interventions in this world. Set <code>itn_first_year</code>, <code>irs_start_year</code> or <code>smc_start_year</code> in the interventions priors
        to see nets, spraying or chemoprevention change transmission (and the rebound when spraying stops).
      </p>
    );
  const chart = (title: string, lines: { key: string; name: string; color: string }[], domain: [number, number | "auto"]) => (
    <div className="small-multiple">
      <h3>{title}</h3>
      <ResponsiveContainer width="100%" height={150}>
        <LineChart data={rows} syncId="interventions" margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--grid)" />
          <XAxis dataKey="period" {...axis} minTickGap={40} />
          <YAxis {...axis} width={44} domain={domain} tickFormatter={(x) => fmt(x, 2)} />
          <Tooltip content={<ChartTooltip />} />
          {lines.map((l) => (
            <Line key={l.key} dataKey={l.key} name={l.name} stroke={l.color} strokeWidth={2} dot={false} isAnimationActive={false} type="stepAfter" />
          ))}
          {lines.length > 1 && <Legend wrapperStyle={{ fontSize: 12 }} />}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
  return (
    <>
      <p className="caption">
        At {result.locations[facility]}. Nets come in campaigns and decay; spraying happens in rounds and its insecticide decays on the walls; chemoprevention protects
        during a window of months. {sprayed > 0 ? `${sprayed} of ${result.locations.length} facilities are sprayed at some point.` : "No facility is sprayed."}
      </p>
      <div className="grid-2 tight">
        {chart("Biting (multiplier)", [{ key: "biting", name: "Biting", color: "var(--series-1)" }], [0, 1])}
        {chart("Mosquito mortality (multiplier)", [{ key: "mortality", name: "Mortality", color: "var(--series-1)" }], [1, "auto"])}
        {chart("Share of infections prevented (SMC)", [{ key: "protection", name: "Protection", color: "var(--series-1)" }], [0, 1])}
        {chart("Spraying effect (share of full)", [{ key: "irs", name: "IRS effect", color: "var(--series-1)" }], [0, 1])}
      </div>
    </>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Dynamics

function CompartmentDiagram({ param }: { param: ParamFn }) {
  const p = (name: string) => param("dynamics", name);
  const pct = (x: number) => `${Math.round(x * 100)}%`;
  const box = (x: number, y: number, label: string, sub: string, w = 96) => (
    <g className="node">
      <rect x={x} y={y} width={w} height={44} rx={8} />
      <text x={x + w / 2} y={y + 19} textAnchor="middle" className="node-label">{label}</text>
      <text x={x + w / 2} y={y + 35} textAnchor="middle" className="node-sub">{sub}</text>
    </g>
  );
  const arrow = (d: string, label: string, lx: number, ly: number, anchor: "middle" | "start" | "end" = "middle", dashed = false) => (
    <g>
      <path d={d} className={dashed ? "edge dashed" : "edge"} markerEnd="url(#arrow2)" />
      {label && <text x={lx} y={ly} textAnchor={anchor} className="edge-label">{label}</text>}
    </g>
  );
  return (
    <div className="diagram-wrap">
      <svg viewBox="0 0 960 400" className="diagram" role="img" aria-label="Compartment model of people and mosquitoes">
        <defs>
          <marker id="arrow2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" className="arrowhead" />
          </marker>
        </defs>
        <text x={10} y={18} className="lane-label">MOSQUITOES</text>
        {box(10, 30, "Larvae L", "habitat × capacity")}
        {box(200, 30, "Susceptible", "Sv")}
        {box(400, 30, "Incubating", "E1 → E2 → E3", 120)}
        {box(610, 30, "Infectious", "Iv")}
        {arrow("M106,52 L196,52", "emerge", 151, 46)}
        {arrow("M296,52 L396,52", "bite the infected", 346, 46)}
        {arrow("M520,52 L606,52", "1 / PDR", 563, 46)}
        <text x={950} y={48} className="edge-label" textAnchor="end">mortality μ from temperature,</text>
        <text x={950} y={62} className="edge-label" textAnchor="end">× nets and spraying</text>

        {arrow("M658,76 C658,170 60,150 60,246", `infectious bites: mosquito → human ${pct(p("mosquito_to_human"))}`, 470, 132, "middle", true)}
        {arrow("M445,188 C445,120 248,130 248,78", "infectiousness to mosquitoes", 262, 106, "start", true)}

        <text x={10} y={186} className="lane-label">PEOPLE</text>
        {box(10, 250, "Susceptible", "S")}
        {box(180, 250, "Liver stage", `${fmt(p("liver_stage_days"))} days`)}
        {box(380, 190, "Clinical, treated", `T · ${fmt(p("treated_days"))} days`, 130)}
        {box(380, 250, "Clinical, untreated", `C · ${fmt(p("untreated_clinical_days"))} days`, 130)}
        {box(380, 310, "Asymptomatic", `A · ${fmt(p("asymptomatic_days"))} days`, 130)}
        {box(620, 250, "Immune", `R · ${fmt(p("immunity_years"))} years`)}

        {arrow("M106,272 L176,272", "infected", 141, 266)}
        {arrow("M276,266 C330,266 330,212 376,212", `clinical ${pct(p("clinical_probability_naive"))} × treated ${pct(p("treatment_seeking"))}`, 368, 184, "end")}
        {arrow("M276,272 L376,272", "", 0, 0)}
        {arrow("M276,278 C330,278 330,332 376,332", `else ${pct(1 - p("clinical_probability_naive"))}`, 322, 350, "end")}
        {arrow("M445,294 L445,306", "", 0, 0)}
        {arrow("M510,212 C570,212 570,266 616,266", "clear", 586, 222)}
        {arrow("M510,332 C570,332 570,278 616,278", "clear", 586, 328)}
        {arrow("M668,294 C668,392 58,392 58,298", `immunity wanes (${fmt(p("immunity_years"))} y)`, 560, 384)}
        {arrow("M716,272 L800,272", "", 0, 0)}
        <text x={806} y={268} className="edge-label" textAnchor="start">reinfected: clinical only</text>
        <text x={806} y={282} className="edge-label" textAnchor="start">{pct(p("clinical_probability_immune"))} of the time</text>
        <text x={950} y={330} className="edge-label" textAnchor="end">+ imported {fmt(p("imported_per_1000_per_year"))} / 1000 / yr</text>
      </svg>
    </div>
  );
}

function CausalChain({ result, world, facility }: { result: SimulationResult; world: number; facility: number }) {
  const s = result.worlds[world].series;
  const pop = result.covariates.population[facility];
  const rows = result.periods.map((period, t) => ({
    period,
    rainfall: result.covariates.rainfall[facility][t],
    habitat: s.true_habitat?.[facility][t],
    eir: s.true_eir?.[facility][t],
    prevalence: s.true_prevalence?.[facility][t],
    incidence: s.true_incidence && pop[t] ? (1000 * (s.true_incidence[facility][t] ?? 0)) / (pop[t] as number) : null,
  }));
  const steps: { key: keyof (typeof rows)[number]; title: string }[] = [
    { key: "rainfall", title: "Rainfall (mm)" },
    { key: "habitat", title: "Larval habitat" },
    { key: "eir", title: "Infectious bites per person (EIR)" },
    { key: "prevalence", title: "Prevalence" },
    { key: "incidence", title: "Treated cases per 1000" },
  ];
  return (
    <div className="chain">
      {steps.map(({ key, title }, i) => (
        <div key={key} className="small-multiple">
          <h3>{i > 0 && <span className="muted">↓ </span>}{title}</h3>
          <ResponsiveContainer width="100%" height={82}>
            <LineChart data={rows} syncId="chain" margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
              <CartesianGrid vertical={false} stroke="var(--grid)" />
              <XAxis dataKey="period" {...axis} minTickGap={50} hide={i < steps.length - 1} />
              <YAxis {...axis} width={44} tickFormatter={(x) => fmt(x, 2)} tickCount={3} />
              <Tooltip content={<ChartTooltip />} />
              <Line dataKey={key} name={title} stroke="var(--series-1)" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      ))}
    </div>
  );
}

function ImmunityScatter({ result, world }: { result: SimulationResult; world: number }) {
  const perYear = perYearOf(result.periods);
  const points = useMemo(() => {
    const pop = result.covariates.population;
    return result.worlds.map((w) =>
      result.locations.map((_, i) => {
        const n = result.periods.length;
        let eir = 0, prev = 0, cases = 0, people = 0;
        for (let t = 0; t < n; t++) {
          eir += w.series.true_eir[i][t] ?? 0;
          prev += w.series.true_prevalence[i][t] ?? 0;
          cases += w.series.true_incidence[i][t] ?? 0;
          people += (pop[i][t] as number) ?? 0;
        }
        return {
          eir: Math.max((eir / n) * perYear, 0.01),
          prevalence: prev / n,
          incidence: (1000 * cases * perYear) / people,
          name: `${result.locations[i]}, world ${w.seed}`,
        };
      }),
    );
  }, [result, perYear]);
  const others = points.filter((_, i) => i !== world).flat();
  const eirs = points.flat().map((p) => p.eir);
  const eirDomain: [number, number] = [Math.min(...eirs, 0.01), Math.max(...eirs, 1) * 1.3];
  const chart = (y: "incidence" | "prevalence", title: string) => (
    <div className="small-multiple">
      <h3>{title}</h3>
      <ResponsiveContainer width="100%" height={240}>
        <ScatterChart margin={{ top: 4, right: 8, bottom: 16, left: 0 }}>
          <CartesianGrid stroke="var(--grid)" />
          <XAxis dataKey="eir" type="number" scale="log" domain={eirDomain} ticks={logTicks(...eirDomain)} {...axis} tickFormatter={(x) => fmt(x, 2)} allowDataOverflow
            label={{ value: "infectious bites per person per year (log)", position: "insideBottom", offset: -8, fontSize: 11, fill: "var(--muted)" }} />
          <YAxis dataKey={y} type="number" {...axis} width={48} tickFormatter={(x) => (y === "prevalence" ? `${Math.round(x * 100)}%` : fmt(x, 2))} />
          <ZAxis range={[36, 36]} />
          <Tooltip content={<ScatterTooltip />} cursor={false} />
          <Scatter data={others} name="Other worlds" fill="var(--baseline)" isAnimationActive={false} />
          <Scatter data={points[world]} name={`World ${result.worlds[world].seed}`} fill="var(--series-1)" stroke="var(--surface-1)" strokeWidth={1} isAnimationActive={false} />
          <Legend verticalAlign="top" wrapperStyle={{ fontSize: 12 }} />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
  return (
    <div className="grid-2 tight">
      {chart("incidence", "Treated cases per 1000 per year")}
      {chart("prevalence", "Mean prevalence")}
    </div>
  );
}

function ScatterTooltip({ active, payload }: { active?: boolean; payload?: { payload: Record<string, number | string> }[] }) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div className="tooltip">
      <div className="tooltip-title">{d.name}</div>
      {Object.entries(d)
        .filter(([k]) => k !== "name")
        .map(([k, v]) => (
          <div key={k} className="tooltip-row">
            <span>{k}</span>
            <b>{typeof v === "number" ? fmt(v) : v}</b>
          </div>
        ))}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Reporting and noise

function ReportingFunnel({ result, world }: { result: SimulationResult; world: number }) {
  const s = result.worlds[world].series;
  const sum = (m: (number | null)[][] | undefined, mask?: (i: number, t: number) => boolean) =>
    (m ?? []).reduce((acc, row, i) => acc + row.reduce<number>((a, x, t) => a + (x !== null && (!mask || mask(i, t)) ? x : 0), 0), 0);
  const reported = (i: number, t: number) => s.disease_cases[i][t] !== null;
  const steps = [
    { label: "All clinical cases", value: sum(s.true_clinical_incidence), note: "in the catchment populations" },
    { label: "Treated at the facility", value: sum(s.true_incidence), note: "treatment seeking" },
    { label: "Tested and recorded", value: sum(s.true_expected_reported), note: "confirmation, stockouts, trends, disruptions" },
    { label: "In periods that were reported", value: sum(s.true_expected_reported, reported), note: "completeness, outages, late starts" },
    { label: "Reported cases (observed)", value: sum(s.disease_cases), note: "negative binomial noise, outliers" },
  ];
  const max = steps[0].value || 1;
  return (
    <div className="funnel" role="table" aria-label="Where the cases go">
      {steps.map((step, i) => (
        <div key={step.label} className="funnel-row" role="row">
          <div className="funnel-label" role="cell">
            {step.label}
            <span className="muted small">{i > 0 ? ` · ${step.note}` : ` · ${step.note}`}</span>
          </div>
          <div className="funnel-bar-wrap" role="cell">
            <div className="funnel-bar" style={{ width: `${Math.max(0.5, (100 * step.value) / max)}%` }} />
          </div>
          <div className="funnel-value" role="cell">
            {Math.round(step.value).toLocaleString("en-US")} <span className="muted">({Math.round((100 * step.value) / max)}%)</span>
          </div>
        </div>
      ))}
    </div>
  );
}

function ReportingGrid({ result, world, facility, onSelect }: { result: SimulationResult; world: number; facility: number; onSelect: (i: number) => void }) {
  const cases = result.worlds[world].series.disease_cases;
  const nF = result.locations.length;
  const nT = result.periods.length;
  const W = 900;
  const labelW = 0;
  const cw = (W - labelW) / nT;
  const ch = Math.max(4, Math.min(12, 360 / nF));
  const [hover, setHover] = useState<{ i: number; t: number } | null>(null);
  const yearTicks = result.periods.map((p, t) => ({ p, t })).filter(({ p }) => p.endsWith("-01") || p.endsWith("-W01"));
  return (
    <div className="grid-wrap">
      <svg viewBox={`0 0 ${W} ${nF * ch + 18}`} width="100%" role="img" aria-label="Reported (filled) and missing (empty) periods per facility"
        onMouseLeave={() => setHover(null)}>
        {cases.map((row, i) => (
          <g key={i} onClick={() => onSelect(i)} style={{ cursor: "pointer" }}>
            {i === facility && <rect x={0} y={i * ch} width={W} height={ch} className="grid-selected" />}
            {row.map((x, t) => (
              <rect key={t} x={labelW + t * cw + 0.5} y={i * ch + 0.5} width={Math.max(cw - 1, 0.5)} height={ch - 1}
                className={x === null ? "cell missing" : "cell reported"} onMouseEnter={() => setHover({ i, t })} />
            ))}
          </g>
        ))}
        {yearTicks.map(({ p, t }) => (
          <text key={p} x={labelW + t * cw} y={nF * ch + 13} className="tick">{p.slice(0, 4)}</text>
        ))}
      </svg>
      <p className="caption">
        {hover ? (
          <>
            <b>{result.locations[hover.i]}</b>, {result.periods[hover.t]}: {cases[hover.i][hover.t] === null ? "not reported" : `${fmt(cases[hover.i][hover.t])} cases`}
          </>
        ) : (
          <>
            <span className="swatch" style={{ background: "var(--series-1)" }} /> reported <span className="swatch hollow" /> missing · selected row: {result.locations[facility]}
          </>
        )}
      </p>
    </div>
  );
}

function NoiseScatter({ result, world }: { result: SimulationResult; world: number }) {
  const s = result.worlds[world].series;
  const points = useMemo(() => {
    const out: { expected: number; observed: number; name: string }[] = [];
    s.disease_cases.forEach((row, i) =>
      row.forEach((x, t) => {
        const e = s.true_expected_reported[i][t];
        if (x !== null && e !== null) out.push({ expected: Math.max(e, 0.5), observed: Math.max(x, 0.5), name: `${result.locations[i]} ${result.periods[t]}` });
      }),
    );
    // Thin out very large runs so the chart stays responsive.
    const step = Math.ceil(out.length / 4000);
    return step > 1 ? out.filter((_, k) => k % step === 0) : out;
  }, [s, result]);
  const max = Math.max(...points.map((p) => Math.max(p.expected, p.observed)), 1);
  return (
    <ResponsiveContainer width="100%" height={320}>
      <ScatterChart margin={{ top: 4, right: 8, bottom: 16, left: 0 }}>
        <CartesianGrid stroke="var(--grid)" />
        <XAxis dataKey="expected" type="number" scale="log" domain={[0.5, max * 1.2]} ticks={logTicks(0.5, max * 1.2)} {...axis} tickFormatter={(x) => fmt(x, 2)} allowDataOverflow
          label={{ value: "expected reported cases (log)", position: "insideBottom", offset: -8, fontSize: 11, fill: "var(--muted)" }} />
        <YAxis dataKey="observed" type="number" scale="log" domain={[0.5, max * 1.2]} ticks={logTicks(0.5, max * 1.2)} {...axis} width={48} tickFormatter={(x) => fmt(x, 2)} allowDataOverflow />
        <ZAxis range={[14, 14]} />
        <ReferenceLine segment={[{ x: 0.5, y: 0.5 }, { x: max * 1.2, y: max * 1.2 }]} stroke="var(--text-secondary)" strokeDasharray="4 3" />
        <Tooltip content={<ScatterTooltip />} cursor={false} />
        <Scatter data={points} name="Facility-periods" fill="var(--series-1)" fillOpacity={0.45} isAnimationActive={false} />
      </ScatterChart>
    </ResponsiveContainer>
  );
}
