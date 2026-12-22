"""Loading the priors and applying overrides.

The defaults are the YAML files in ``malaria_sim/priors/``, one per module. They can be changed in two ways:

- a priors file, ``{module: {parameter: spec}}``, replacing whole specs (for example a broad prior for corpus
  generation, or a country's narrowed priors);
- flat options, ``{parameter: value}``. A plain number sets the parameter's value (and
  keeps its variation between facilities, if it has one); a dict replaces the whole spec. Parameter names are
  unique across modules, so a flat name finds its module.
"""

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

PRIORS_DIR = Path(__file__).parent / "priors"
SPECIAL_OPTIONS = {"seed", "priors"}

def default_priors() -> dict[str, dict[str, Any]]:
    return {path.stem: yaml.safe_load(path.read_text()) or {} for path in sorted(PRIORS_DIR.glob("*.yaml"))}


def merge_priors(priors: dict, overrides: dict) -> dict:
    """Replace the specs in ``priors`` with those in ``overrides`` ({module: {parameter: spec}})."""
    merged = deepcopy(priors)
    for module, params in (overrides or {}).items():
        if module not in merged:
            raise ValueError(f"unknown module {module!r} in priors; modules are {sorted(merged)}")
        for name, spec in params.items():
            if name not in merged[module]:
                raise ValueError(f"unknown parameter {module}.{name}; known: {sorted(merged[module])}")
            merged[module][name] = spec
    return merged


def apply_options(priors: dict, options: dict) -> dict:
    """Apply flat options, ``{parameter: value}``, to the priors."""
    merged = deepcopy(priors)
    owner = {name: module for module, params in merged.items() for name in params}
    unknown = sorted(set(options) - set(owner) - SPECIAL_OPTIONS)
    if unknown:
        raise ValueError(f"unknown simulation options: {unknown}")
    for name, value in options.items():
        if name in SPECIAL_OPTIONS:
            continue
        spec = merged[owner[name]][name]
        if not isinstance(value, dict) and isinstance(spec, dict) and "facility" in spec:
            spec["value"] = value
        else:
            merged[owner[name]][name] = value
    return merged


def load(options: dict | None = None, priors_file: str | None = None, base: dict | None = None) -> tuple[int, dict]:
    """The seed and the priors after applying a priors file and flat options to ``base`` (default
    ``default_priors()``)."""
    options = dict(options or {})
    priors = deepcopy(base) if base is not None else default_priors()
    priors_file = priors_file or options.get("priors") or None
    if priors_file:
        priors = merge_priors(priors, yaml.safe_load(Path(priors_file).read_text()))
    return int(options.get("seed", 0)), apply_options(priors, options)
