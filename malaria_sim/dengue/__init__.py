"""Dengue: a mechanistic simulator of reported dengue cases driven by temperature and rainfall.

The same framework as the malaria simulator (``malaria_sim.model.run`` with a pipeline of modules, priors as
YAML), with two dengue modules and the malaria simulator's reporting and observation noise:

- ``climate`` (``dengue/climate.py``): temperature to the traits of *Aedes aegypti* and the dengue virus, from the
  thermal performance curves fitted by Mordecai et al. (2017), and rainfall to container habitat;
- ``dynamics`` (``dengue/dynamics.py``): four serotypes in people, with temporary cross-protection after a first
  infection and full immunity after a second, transmitted by mosquitoes;
- ``reporting`` and ``noise`` (``malaria_sim/modules``): the share of symptomatic cases recorded, reporting
  drift and gaps, and negative binomial counts.

    from malaria_sim import dengue
    from malaria_sim.model import run
    arrays, checkpoint = run(ctx, dengue.default_priors(), seed, pipeline=dengue.PIPELINE)

The defaults in ``dengue/priors/`` are for provinces of Southeast Asia; see each file for sources.
"""

from pathlib import Path

import yaml

from ..modules import noise, reporting
from . import climate, dynamics

PIPELINE = (climate, dynamics, reporting, noise)
PRIORS_DIR = Path(__file__).parent / "priors"


def default_priors() -> dict:
    """The dengue defaults, one file per module of ``PIPELINE``."""
    return {path.stem: yaml.safe_load(path.read_text()) or {} for path in sorted(PRIORS_DIR.glob("*.yaml"))}
