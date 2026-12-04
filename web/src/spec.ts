// Helpers for prior specs; the format is documented in malaria_sim/priors.py.
import type { Priors, Spec } from "./api";

export const DISTRIBUTIONS: Record<string, string[]> = {
  normal: ["loc", "scale"],
  lognormal: ["median", "sigma"],
  halfnormal: ["scale"],
  uniform: ["low", "high"],
  randint: ["low", "high"],
  beta: ["mean", "concentration"],
  choice: ["values"],
};

export const SCALES = ["log", "logit", "identity"];

export type SpecObject = { [key: string]: Spec };
export type Mode = "fixed" | "dist" | "varying" | "raw";

export function isObject(spec: Spec): spec is SpecObject {
  return typeof spec === "object" && spec !== null && !Array.isArray(spec);
}

export function isVarying(spec: Spec): spec is SpecObject {
  return isObject(spec) && "value" in spec && "facility" in spec;
}

export function modeOf(spec: Spec): Mode {
  if (isVarying(spec)) return "varying";
  if (isObject(spec) && "dist" in spec) return "dist";
  if (typeof spec === "number") return "fixed";
  return "raw";
}

/** A typical value of a spec, used when switching between modes. */
export function central(spec: Spec): number {
  if (typeof spec === "number") return spec;
  if (isVarying(spec)) return central(spec.value);
  if (isObject(spec)) {
    const n = (key: string) => central(spec[key]);
    switch (spec.dist) {
      case "normal":
        return n("loc");
      case "lognormal":
        return n("median");
      case "halfnormal":
        return n("scale") * 0.6745;
      case "uniform":
      case "randint":
        return (n("low") + n("high")) / 2;
      case "beta":
        return n("mean");
      case "choice":
        return Array.isArray(spec.values) && spec.values.length ? central(spec.values[0]) : 0;
    }
  }
  if (Array.isArray(spec) && spec.length) return central(spec[0]);
  return 0;
}

const round = (x: number) => Number(x.toPrecision(3));

/** A distribution centred on ``value``, to start from when the user picks a distribution. */
export function distAround(dist: string, value: number): SpecObject {
  const v = value;
  const spread = Math.abs(v) * 0.3 || 1;
  switch (dist) {
    case "normal":
      return { dist, loc: v, scale: round(spread) };
    case "lognormal":
      return { dist, median: v > 0 ? v : 1, sigma: 0.3 };
    case "halfnormal":
      return { dist, scale: round(Math.abs(v) / 0.6745 || 1) };
    case "uniform":
      return { dist, low: round(v - spread), high: round(v + spread) };
    case "randint":
      return { dist, low: Math.floor(v), high: Math.floor(v) + 2 };
    case "beta":
      return { dist, mean: v > 0 && v < 1 ? v : 0.5, concentration: 10 };
    case "choice":
      return { dist, values: [v] };
  }
  return { dist };
}

export function withMode(spec: Spec, mode: Mode): Spec {
  const v = central(spec);
  switch (mode) {
    case "fixed":
      return v;
    case "dist":
      if (isVarying(spec) && modeOf(spec.value) === "dist") return spec.value;
      return distAround(v > 0 ? "lognormal" : "normal", v);
    case "varying":
      return { value: isObject(spec) && "dist" in spec ? spec : v, facility: { sd: 0.5, scale: v > 0 && v < 1 ? "logit" : "log" } };
    case "raw":
      return spec;
  }
}

export function same(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

/** The specs in ``current`` that differ from ``defaults``: the overrides sent to the API and exported as YAML. */
export function diff(defaults: Priors, current: Priors): Priors {
  const out: Priors = {};
  for (const [module, params] of Object.entries(current)) {
    for (const [name, spec] of Object.entries(params)) {
      if (!same(defaults[module]?.[name], spec)) (out[module] ??= {})[name] = spec;
    }
  }
  return out;
}

export function merge(base: Priors, overrides: Priors): Priors {
  const out: Priors = structuredClone(base);
  for (const [module, params] of Object.entries(overrides ?? {})) {
    if (!out[module]) throw new Error(`unknown module ${module}`);
    for (const [name, spec] of Object.entries(params ?? {})) {
      if (!(name in out[module])) throw new Error(`unknown parameter ${module}.${name}`);
      out[module][name] = spec;
    }
  }
  return out;
}

/** Read a number or a nested spec from a text field: ``0.3``, ``{"dist": "uniform", "low": 0, "high": 1}`` or ``[1, 2]``. */
export function parseSpecText(text: string): Spec | undefined {
  const trimmed = text.trim();
  if (trimmed === "") return undefined;
  const number = Number(trimmed);
  if (!Number.isNaN(number)) return number;
  try {
    return JSON.parse(trimmed);
  } catch {
    return undefined;
  }
}

export function specText(spec: Spec | undefined): string {
  if (spec === undefined) return "";
  return typeof spec === "number" ? String(spec) : JSON.stringify(spec);
}

/** A short human summary of a spec, shown in the parameter list. */
export function describe(spec: Spec): string {
  if (typeof spec === "number") return fmt(spec);
  if (isVarying(spec)) {
    const f = spec.facility as SpecObject;
    return `${describe(spec.value)} · varies by facility (sd ${describe(f.sd ?? 0)}, ${f.scale ?? "log"})`;
  }
  if (isObject(spec) && "dist" in spec) {
    const args = (DISTRIBUTIONS[spec.dist as string] ?? []).map((key) => `${key} ${describe(spec[key])}`);
    return `${spec.dist}(${args.join(", ")})`;
  }
  return JSON.stringify(spec);
}

export function fmt(x: number | null | undefined, digits = 3): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  if (x === 0) return "0";
  const abs = Math.abs(x);
  if (abs >= 1e5 || abs < 1e-3) return x.toExponential(2);
  if (abs >= 1000) return Math.round(x).toLocaleString("en-US");
  return String(Number(x.toPrecision(digits)));
}
