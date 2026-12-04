"""The simulation modules, in the order they run.

Each module is a Python module with:

- ``NAME``: its name, which is also the name of its prior file ``malaria_sim/priors/<NAME>.yaml``;
- ``INPUTS``: the arrays it needs from earlier modules;
- ``OUTPUTS``: the arrays it adds;
- ``run(ctx, params, inputs, state) -> (outputs, state)``: computes ``OUTPUTS`` for all facilities, as arrays of
  shape (facilities, periods), and returns the state a continued simulation needs (``state`` is ``None`` at the
  start). ``params("name")`` samples the module's priors as NumPyro sites; other randomness is sampled with
  ``numpyro.sample`` inside the module.

Modules talk to each other only through these named arrays, so one can be replaced by another with the same
inputs and outputs (for example a P. vivax model in place of ``dynamics``) without touching
the rest.
"""

from . import climate, dynamics, interventions, latent_incidence, noise, reporting

DEFAULT_PIPELINE = (climate, interventions, dynamics, reporting, noise)
# Reporting on its own: incidence is a latent curve per parent, with no climate or transmission.
LATENT_PIPELINE = (latent_incidence, reporting, noise)
