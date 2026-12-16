"""Shared configuration for the parallel implementation.

Rank 0 loads `config.json` once and broadcasts it to every rank so all
processes agree on paths/models/thresholds. Paths are resolved against this
file's directory so the harness works regardless of the mpiexec working
directory.
"""

import json
from pathlib import Path

PARALLEL_DIR = Path(__file__).resolve().parent
REPO_ROOT = PARALLEL_DIR.parents[1]
CONFIG_PATH = PARALLEL_DIR / "config.json"

# Single writer/reader helper so all modules use the same config object.
_CONFIG: dict | None = None


def load_config() -> dict:
    """Load config.json (rank 0) with repo-relative paths resolved."""
    global _CONFIG
    if _CONFIG is not None:
        return _CONFIG
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)
    paths = cfg.get("paths", {})
    paths["synthea_csv"] = str((PARALLEL_DIR / paths["synthea_csv"]).resolve())
    paths["queries"] = str((PARALLEL_DIR / paths["queries"]).resolve())
    paths["security_cases"] = str((PARALLEL_DIR / paths["security_cases"]).resolve())
    paths["results_dir"] = str((PARALLEL_DIR / paths["results_dir"]).resolve())
    paths["plots_dir"] = str((PARALLEL_DIR / paths["plots_dir"]).resolve())
    _CONFIG = cfg
    return cfg


def default_queries_path() -> str:
    return load_config()["paths"]["queries"]


def default_security_cases_path() -> str:
    return load_config()["paths"]["security_cases"]
