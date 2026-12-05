"""Register implemented exercises here; declared names are not implementations."""
from importlib import import_module
from ..schemas import EXERCISES

MODULES = {"wall_ball": "hyrox.exercises.wall_ball",
           "sandbag_lunge": "hyrox.exercises.sandbag_lunge",
           "sled_push": "hyrox.exercises.sled_push",
           "sled_pull": "hyrox.exercises.sled_pull"}


def get_exercise(name):
    if name not in EXERCISES:
        raise ValueError(f"Unknown exercise: {name}")
    if name not in MODULES:
        raise NotImplementedError(f"{name} is planned, not implemented. Implemented: {', '.join(MODULES)}")
    return import_module(MODULES[name])
