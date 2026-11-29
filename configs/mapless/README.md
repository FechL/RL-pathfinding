# Mapless configuration

The current implementation's single source of environment defaults is the Config dataclass in controllers/micromouse/mapless/core.py. Stage C/D must serialize its exact fields and world hash into run metadata; no separate conflicting default config. Experiment budgets and Q/SAC defaults are in docs/EXPERIMENT_PROTOCOL.md. Freeze environment and reward before final runs.
