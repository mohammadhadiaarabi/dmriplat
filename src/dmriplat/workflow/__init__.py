"""Modular workflows: pick the modules (steps) and their parameters; see ``engine`` and ``modules``."""
from .engine import REGISTRY, dump_workflow, load_workflow, plan, run_workflow, schema  # noqa: F401
from . import modules  # noqa: F401  (registers the modules)
from .presets import PRESETS, preset  # noqa: F401
from .. import addons as _addons

_addons.register()                      # allowed add-ons appear beside dmriplat's own modules
