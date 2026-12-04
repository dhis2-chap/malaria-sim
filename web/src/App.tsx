import yaml from "js-yaml";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Config, CovariateSettings, Priors, SimulationResult, Spec } from "./api";
import { fetchConfig, simulate } from "./api";
import { PriorEditor } from "./PriorEditor";
import { Results } from "./Results";
import { diff, merge, same } from "./spec";

const CLIMATE_SETTINGS: { key: string; label: string; step: number }[] = [
  { key: "annual_rainfall", label: "Annual rainfall (mm)", step: 50 },
  { key: "rain_peak_month", label: "Peak rain month", step: 0.5 },
  { key: "rain_season_sd_months", label: "Rainy season width (months)", step: 0.25 },
  { key: "rainfall_gradient", label: "Rainfall gradient (mm / °N)", step: 10 },
  { key: "mean_temperature", label: "Mean temperature (°C)", step: 0.5 },
  { key: "temperature_amplitude", label: "Temperature amplitude (°C)", step: 0.5 },
  { key: "hottest_month", label: "Hottest month", step: 0.5 },
  { key: "warming_per_year", label: "Warming (°C / year)", step: 0.01 },
  { key: "population_median", label: "Median population", step: 1000 },
  { key: "n_clusters", label: "Facility clusters", step: 1 },
];

interface RunSettings {
  covariates: CovariateSettings;
  first_seed: number;
  n_worlds: number;
}

const INITIAL_SETTINGS: RunSettings = {
  covariates: { n_facilities: 25, period: "month", n_years: 6, start: "2015-01", seed: 0, extra: {} },
  first_seed: 0,
  n_worlds: 4,
};

export default function App() {
  const [config, setConfig] = useState<Config | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [priors, setPriors] = useState<Priors>({});
  const [settings, setSettings] = useState<RunSettings>(INITIAL_SETTINGS);
  const [result, setResult] = useState<SimulationResult | null>(null);
  const [ranWith, setRanWith] = useState<string>("");
  const [running, setRunning] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [preset, setPreset] = useState("defaults");
  const abort = useRef<AbortController | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const defaults = useMemo<Priors>(() => {
    if (!config) return {};
    return Object.fromEntries(
      Object.entries(config.modules).map(([m, info]) => [m, Object.fromEntries(Object.entries(info.params).map(([n, p]) => [n, p.spec]))]),
    );
  }, [config]);

  useEffect(() => {
    fetchConfig()
      .then((c) => {
        setConfig(c);
        setPriors(Object.fromEntries(Object.entries(c.modules).map(([m, info]) => [m, Object.fromEntries(Object.entries(info.params).map(([n, p]) => [n, p.spec]))])));
      })
      .catch((e) => setLoadError(String(e.message ?? e)));
  }, []);

  const overrides = useMemo(() => diff(defaults, priors), [defaults, priors]);
  const requestKey = JSON.stringify({ overrides, settings });
  const nChanged = Object.values(overrides).reduce((n, p) => n + Object.keys(p).length, 0);

  const run = useCallback(async () => {
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    setRunning(true);
    setError(null);
    const started = Date.now();
    const timer = setInterval(() => setElapsed((Date.now() - started) / 1000), 200);
    try {
      const r = await simulate({ overrides, ...settings }, controller.signal);
      setResult(r);
      setRanWith(requestKey);
    } catch (e) {
      if ((e as Error).name !== "AbortError") setError((e as Error).message);
    } finally {
      clearInterval(timer);
      if (abort.current === controller) setRunning(false);
    }
  }, [overrides, settings, requestKey]);

  // Run once when the app has loaded, so there is something to look at.
  const ranOnce = useRef(false);
  useEffect(() => {
    if (config && !ranOnce.current) {
      ranOnce.current = true;
      run();
    }
  }, [config, run]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") run();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [run]);

  const setSpec = (module: string, name: string, spec: Spec) =>
    setPriors((p) => ({ ...p, [module]: { ...p[module], [name]: spec } }));

  const applyPreset = (name: string) => {
    if (!config) return;
    setPreset(name);
    try {
      setPriors(merge(defaults, config.presets[name]));
      setError(null);
    } catch (e) {
      setError(`preset ${name}: ${(e as Error).message}`);
    }
  };

  const exportYaml = () => {
    const text = `# Prior overrides for malaria-sim; use with --priors or load(priors_file=...)\n${yaml.dump(overrides, { flowLevel: 3, lineWidth: 120 })}`;
    const url = URL.createObjectURL(new Blob([text], { type: "text/yaml" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "priors.yaml";
    a.click();
    URL.revokeObjectURL(url);
  };

  const importYaml = async (file: File) => {
    try {
      const loaded = (yaml.load(await file.text()) ?? {}) as Priors;
      setPriors(merge(defaults, loaded));
      setPreset("");
      setError(null);
    } catch (e) {
      setError(`${file.name}: ${(e as Error).message}`);
    }
  };

  const setCov = (key: keyof CovariateSettings, value: number | string) =>
    setSettings((s) => ({ ...s, covariates: { ...s.covariates, [key]: value } }));
  const setExtra = (key: string, value: number | undefined) =>
    setSettings((s) => {
      const extra = { ...s.covariates.extra };
      if (value === undefined || Number.isNaN(value)) delete extra[key];
      else extra[key] = value;
      return { ...s, covariates: { ...s.covariates, extra } };
    });

  if (loadError)
    return (
      <div className="boot">
        <h1>Could not reach the simulator API</h1>
        <p className="error">{loadError}</p>
        <p>
          Start it with <code>uv run --group web uvicorn malaria_sim.server:app --port 8000</code> in the repository root.
        </p>
      </div>
    );
  if (!config) return <div className="boot">Loading priors…</div>;

  const stale = result !== null && ranWith !== requestKey;

  return (
    <div className="app">
      <header className="topbar">
        <h1>Malaria simulator</h1>
        <span className="muted">Set priors, draw worlds, and look at what they simulate.</span>
      </header>
      <aside className="sidebar">
        <div className="sidebar-actions">
          <label className="field inline">
            <span>Start from</span>
            <select value={preset} onChange={(e) => applyPreset(e.target.value)}>
              {preset === "" && <option value="">imported file</option>}
              {Object.keys(config.presets).map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
          </label>
          <div className="button-row">
            <button onClick={() => fileInput.current?.click()}>Import YAML</button>
            <button onClick={exportYaml} disabled={nChanged === 0}>
              Export YAML
            </button>
            <button onClick={() => applyPreset("defaults")} disabled={nChanged === 0}>
              Reset all
            </button>
          </div>
          <input ref={fileInput} type="file" accept=".yaml,.yml" hidden onChange={(e) => e.target.files?.[0] && importYaml(e.target.files[0])} />
          <p className="muted small">{nChanged === 0 ? "All priors at their defaults." : `${nChanged} prior${nChanged > 1 ? "s" : ""} changed from the defaults.`}</p>
        </div>
        <PriorEditor config={config} defaults={defaults} priors={priors} onChange={setSpec} />
      </aside>
      <main className="main">
        <section className="card run-card">
          <div className="run-fields">
            <NumberField label="Facilities" value={settings.covariates.n_facilities} min={1} max={300} onChange={(v) => setCov("n_facilities", v)} />
            <NumberField label="Years" value={settings.covariates.n_years} min={1} max={30} onChange={(v) => setCov("n_years", v)} />
            <label className="field">
              <span>Period</span>
              <select value={settings.covariates.period} onChange={(e) => setCov("period", e.target.value)}>
                <option value="month">month</option>
                <option value="week">week</option>
              </select>
            </label>
            <NumberField label="Worlds" value={settings.n_worlds} min={1} max={8} onChange={(v) => setSettings((s) => ({ ...s, n_worlds: v }))} />
            <NumberField label="First seed" value={settings.first_seed} min={0} onChange={(v) => setSettings((s) => ({ ...s, first_seed: v }))} />
            <NumberField label="Covariate seed" value={settings.covariates.seed} min={0} onChange={(v) => setCov("seed", v)} />
            <div className="run-button">
              <button className="primary" onClick={run} disabled={running}>
                {running ? `Simulating… ${elapsed.toFixed(0)}s` : "Run"}
              </button>
              <span className="muted small">⌘/Ctrl + Enter</span>
            </div>
          </div>
          <details className="climate-settings">
            <summary>Climate and population covariates</summary>
            <div className="run-fields">
              {CLIMATE_SETTINGS.map(({ key, label, step }) => (
                <NumberField key={key} label={label} step={step}
                  value={(settings.covariates.extra[key] as number | undefined) ?? (config.covariate_defaults[key] as number)}
                  onChange={(v) => setExtra(key, v === config.covariate_defaults[key] ? undefined : v)} />
              ))}
            </div>
            <p className="muted small">Generated by scripts/make_covariates.py with these arguments.</p>
          </details>
          {error && <p className="error">{error}</p>}
          {running && !result && <p className="muted">The first run compiles the model and takes a little longer.</p>}
        </section>
        {result ? <Results result={result} stale={stale} priors={priors} /> : !running && <p className="muted">No results yet.</p>}
      </main>
    </div>
  );
}

function NumberField({ label, value, onChange, min, max, step }: { label: string; value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number }) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const commit = () => {
    const v = Number(text);
    if (text.trim() === "" || Number.isNaN(v)) setText(String(value));
    else if (!same(v, value)) onChange(v);
  };
  return (
    <label className="field">
      <span>{label}</span>
      <input type="number" value={text} min={min} max={max} step={step ?? 1} onChange={(e) => setText(e.target.value)} onBlur={commit}
        onKeyDown={(e) => e.key === "Enter" && commit()} />
    </label>
  );
}
