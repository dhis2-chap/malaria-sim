// Types and calls for the API in malaria_sim/server.py.

export type Spec = number | string | boolean | null | Spec[] | { [key: string]: Spec };
export type Priors = Record<string, Record<string, Spec>>;

export interface ParamInfo {
  spec: Spec;
  help: string;
}

export interface Config {
  modules: Record<string, { description: string; params: Record<string, ParamInfo> }>;
  presets: Record<string, Priors>;
  covariate_defaults: Record<string, number | string | number[]>;
  series: string[];
}

export interface World {
  seed: number;
  series: Record<string, (number | null)[][]>;
  params: { name: string; value?: number; median?: number; min?: number; max?: number }[];
}

export interface SimulationResult {
  periods: string[];
  locations: string[];
  coords: [number, number][];
  covariates: Record<string, (number | null)[][]>;
  worlds: World[];
}

export interface CovariateSettings {
  n_facilities: number;
  period: string;
  n_years: number;
  start: string;
  seed: number;
  extra: Record<string, number | number[]>;
}

async function post<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) throw new Error(await errorMessage(response));
  return response.json();
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d: { loc: string[]; msg: string }) => `${d.loc.join(".")}: ${d.msg}`).join("; ");
    return JSON.stringify(body);
  } catch {
    return `${response.status} ${response.statusText}`;
  }
}

export async function fetchConfig(): Promise<Config> {
  const response = await fetch("/api/config");
  if (!response.ok) throw new Error(await errorMessage(response));
  return response.json();
}

export function fetchPriorSamples(spec: Spec, signal?: AbortSignal): Promise<{ samples: number[] }> {
  return post("/api/prior_samples", { spec, n: 2000 }, signal);
}

export function simulate(
  body: { overrides: Priors; covariates: CovariateSettings; first_seed: number; n_worlds: number },
  signal?: AbortSignal,
): Promise<SimulationResult> {
  return post("/api/simulate", body, signal);
}
