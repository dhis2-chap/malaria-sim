import { useEffect, useMemo, useState } from "react";
import type { Config, Priors, Spec } from "./api";
import { fetchPriorSamples } from "./api";
import {
  DISTRIBUTIONS,
  SCALES,
  type Mode,
  type SpecObject,
  describe,
  distAround,
  central,
  fmt,
  isObject,
  modeOf,
  parseSpecText,
  same,
  specText,
  withMode,
} from "./spec";

interface Props {
  config: Config;
  defaults: Priors;
  priors: Priors;
  onChange: (module: string, name: string, spec: Spec) => void;
}

export function PriorEditor({ config, defaults, priors, onChange }: Props) {
  const modules = Object.keys(config.modules);
  const [module, setModule] = useState(modules[0]);
  const [query, setQuery] = useState("");
  const [onlyChanged, setOnlyChanged] = useState(false);
  const [open, setOpen] = useState<string | null>(null);

  const changedCount = (m: string) =>
    Object.keys(priors[m] ?? {}).filter((name) => !same(priors[m][name], defaults[m][name])).length;

  const searching = query.trim().length > 0 || onlyChanged;
  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = searching ? modules : [module];
    return list.flatMap((m) =>
      Object.keys(priors[m] ?? {})
        .filter((name) => !q || name.toLowerCase().includes(q) || config.modules[m].params[name]?.help.toLowerCase().includes(q))
        .filter((name) => !onlyChanged || !same(priors[m][name], defaults[m][name]))
        .map((name) => ({ module: m, name })),
    );
  }, [query, onlyChanged, module, priors, defaults, config, modules, searching]);

  return (
    <div className="prior-editor">
      <div className="module-tabs" role="tablist">
        {modules.map((m) => (
          <button
            key={m}
            role="tab"
            aria-selected={!searching && m === module}
            className={!searching && m === module ? "tab active" : "tab"}
            onClick={() => {
              setModule(m);
              setQuery("");
              setOnlyChanged(false);
            }}
          >
            {m}
            {changedCount(m) > 0 && <span className="badge">{changedCount(m)}</span>}
          </button>
        ))}
      </div>
      <div className="filter-row">
        <input type="search" placeholder="Search all parameters…" value={query} onChange={(e) => setQuery(e.target.value)} />
        <label className="check">
          <input type="checkbox" checked={onlyChanged} onChange={(e) => setOnlyChanged(e.target.checked)} /> changed only
        </label>
      </div>
      {!searching && <p className="module-description">{config.modules[module].description}</p>}
      <ul className="param-list">
        {rows.map(({ module: m, name }) => {
          const key = `${m}.${name}`;
          const spec = priors[m][name];
          const changed = !same(spec, defaults[m][name]);
          return (
            <li key={key} className={changed ? "param changed" : "param"}>
              <button className="param-head" onClick={() => setOpen(open === key ? null : key)} aria-expanded={open === key}>
                <span className="param-name">
                  {searching && <span className="muted">{m}.</span>}
                  {name}
                </span>
                <span className="param-summary">{describe(spec)}</span>
              </button>
              {open === key && (
                <div className="param-body">
                  {config.modules[m].params[name]?.help && <p className="help">{config.modules[m].params[name].help}</p>}
                  <SpecEditor spec={spec} onChange={(s) => onChange(m, name, s)} />
                  {changed && (
                    <button className="link" onClick={() => onChange(m, name, defaults[m][name])}>
                      Reset to default ({describe(defaults[m][name])})
                    </button>
                  )}
                </div>
              )}
            </li>
          );
        })}
        {rows.length === 0 && <li className="muted empty">No parameters match.</li>}
      </ul>
    </div>
  );
}

const MODE_LABELS: Record<Mode, string> = { fixed: "Fixed", dist: "Distribution", varying: "Varies by facility", raw: "JSON" };

function SpecEditor({ spec, onChange }: { spec: Spec; onChange: (spec: Spec) => void }) {
  const mode = modeOf(spec);
  const modes: Mode[] = mode === "raw" ? ["raw", "fixed", "dist"] : ["fixed", "dist", "varying"];
  return (
    <div className="spec-editor">
      <div className="segmented" role="radiogroup">
        {modes.map((m) => (
          <button key={m} role="radio" aria-checked={m === mode} className={m === mode ? "active" : ""} onClick={() => onChange(withMode(spec, m))}>
            {MODE_LABELS[m]}
          </button>
        ))}
      </div>
      {mode === "fixed" && <SpecField label="value" spec={spec} onChange={onChange} />}
      {mode === "dist" && <DistEditor spec={spec as SpecObject} onChange={onChange} />}
      {mode === "varying" && <VaryingEditor spec={spec as SpecObject} onChange={onChange} />}
      {mode === "raw" && <SpecField label="value" spec={spec} onChange={onChange} wide />}
      {(mode === "dist" || mode === "varying") && <PriorPreview spec={spec} />}
    </div>
  );
}

function DistEditor({ spec, onChange }: { spec: SpecObject; onChange: (spec: Spec) => void }) {
  const dist = spec.dist as string;
  return (
    <div className="fields">
      <label className="field">
        <span>distribution</span>
        <select value={dist} onChange={(e) => onChange(distAround(e.target.value, central(spec)))}>
          {Object.keys(DISTRIBUTIONS).map((d) => (
            <option key={d}>{d}</option>
          ))}
        </select>
      </label>
      {(DISTRIBUTIONS[dist] ?? []).map((arg) => (
        <SpecField key={arg} label={arg} spec={spec[arg]} onChange={(value) => onChange({ ...spec, [arg]: value })} wide={arg === "values"} />
      ))}
    </div>
  );
}

function VaryingEditor({ spec, onChange }: { spec: SpecObject; onChange: (spec: Spec) => void }) {
  const facility = (isObject(spec.facility) ? spec.facility : {}) as SpecObject;
  const setFacility = (key: string, value: Spec | undefined) => {
    const next = { ...facility };
    if (value === undefined) delete next[key];
    else next[key] = value;
    onChange({ ...spec, facility: next });
  };
  const valueMode = modeOf(spec.value);
  return (
    <div className="varying">
      <div className="subhead">Typical value</div>
      <div className="segmented small">
        {(["fixed", "dist"] as Mode[]).map((m) => (
          <button key={m} className={m === valueMode ? "active" : ""} onClick={() => onChange({ ...spec, value: withMode(spec.value, m) })}>
            {MODE_LABELS[m]}
          </button>
        ))}
      </div>
      {valueMode === "dist" ? (
        <DistEditor spec={spec.value as SpecObject} onChange={(value) => onChange({ ...spec, value })} />
      ) : (
        <SpecField label="value" spec={spec.value} onChange={(value) => onChange({ ...spec, value })} />
      )}
      <div className="subhead">Variation between facilities</div>
      <div className="fields">
        <SpecField label="sd" spec={facility.sd ?? 0} onChange={(v) => setFacility("sd", v)} />
        <label className="field">
          <span>scale</span>
          <select value={(facility.scale as string) ?? "log"} onChange={(e) => setFacility("scale", e.target.value)}>
            {SCALES.map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </label>
        <SpecField label="spatial_fraction" spec={facility.spatial_fraction ?? 0} onChange={(v) => setFacility("spatial_fraction", v)} />
        <SpecField label="range_km" spec={facility.range_km ?? 75} onChange={(v) => setFacility("range_km", v)} />
      </div>
    </div>
  );
}

/** A text field holding a number or a nested spec as JSON; commits on blur or Enter. */
function SpecField({ label, spec, onChange, wide }: { label: string; spec: Spec | undefined; onChange: (spec: Spec) => void; wide?: boolean }) {
  const [text, setText] = useState(specText(spec));
  const [invalid, setInvalid] = useState(false);
  useEffect(() => {
    setText(specText(spec));
    setInvalid(false);
  }, [spec]);
  const commit = () => {
    const parsed = parseSpecText(text);
    if (parsed === undefined) {
      setInvalid(true);
      return;
    }
    setInvalid(false);
    if (!same(parsed, spec)) onChange(parsed);
  };
  return (
    <label className={wide ? "field wide" : "field"}>
      <span>{label}</span>
      <input
        className={invalid ? "invalid" : ""}
        value={text}
        spellCheck={false}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => e.key === "Enter" && commit()}
        title="A number, or a nested spec as JSON, e.g. {&quot;dist&quot;: &quot;uniform&quot;, &quot;low&quot;: 0, &quot;high&quot;: 1}"
      />
    </label>
  );
}

/** Histogram of draws from the prior, from the API so it uses the simulator's own sampling. */
function PriorPreview({ spec }: { spec: Spec }) {
  const [samples, setSamples] = useState<number[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const key = JSON.stringify(isObject(spec) && "facility" in spec ? spec.value : spec);
  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(() => {
      fetchPriorSamples(spec, controller.signal)
        .then((r) => {
          setSamples(r.samples);
          setError(null);
        })
        .catch((e) => {
          if (e.name !== "AbortError") setError(String(e.message ?? e));
        });
    }, 250);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  if (error) return <p className="error small">{error}</p>;
  if (!samples || samples.length < 2) return null;
  return <Histogram samples={samples} />;
}

function Histogram({ samples }: { samples: number[] }) {
  const sorted = [...samples].sort((a, b) => a - b);
  const q = (p: number) => sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
  const lo = q(0.005);
  const hi = q(0.995);
  const distinct = new Set(sorted).size;
  const nBins = Math.min(40, Math.max(distinct, 1));
  const width = hi > lo ? (hi - lo) / nBins : 1;
  const counts = new Array(nBins).fill(0);
  for (const x of sorted) {
    if (x < lo || x > hi) continue;
    counts[Math.min(nBins - 1, Math.floor((x - lo) / width))]++;
  }
  const max = Math.max(...counts);
  const W = 280;
  const H = 64;
  const bw = W / nBins;
  const [hover, setHover] = useState<number | null>(null);
  return (
    <figure className="histogram">
      <svg viewBox={`0 0 ${W} ${H + 14}`} width="100%" role="img" aria-label={`Prior draws: median ${fmt(q(0.5))}, 90% between ${fmt(q(0.05))} and ${fmt(q(0.95))}`}>
        <line x1={0} x2={W} y1={H} y2={H} className="axis-line" />
        {counts.map((c, i) => {
          const h = max ? (c / max) * (H - 4) : 0;
          return (
            <g key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
              <rect x={i * bw} y={0} width={bw} height={H} fill="transparent" />
              {h > 0 && <rect x={i * bw + 1} y={H - h} width={Math.max(bw - 2, 1)} height={h} rx={Math.min(2, bw / 4)} className={hover === i ? "bar hover" : "bar"} />}
            </g>
          );
        })}
        <text x={0} y={H + 12} className="tick">
          {fmt(lo)}
        </text>
        <text x={W} y={H + 12} className="tick" textAnchor="end">
          {fmt(hi)}
        </text>
      </svg>
      <figcaption>
        {hover !== null ? (
          <>
            {fmt(lo + hover * width)} – {fmt(lo + (hover + 1) * width)}: {((counts[hover] / samples.length) * 100).toFixed(1)}% of draws
          </>
        ) : (
          <>
            median <b>{fmt(q(0.5))}</b> · 90% in [{fmt(q(0.05))}, {fmt(q(0.95))}]
          </>
        )}
      </figcaption>
    </figure>
  );
}
