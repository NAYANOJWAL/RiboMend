"""Single source of initial and frozen configuration settings."""

import hashlib
import json

PRIMARY_RANGE = (30, 120)
VALID_BASES = frozenset("ACGU")
VALID_PAIRS = {"AU", "UA", "CG", "GC", "GU", "UG"}
TEMPERATURE = 37.0
DANGLES = 2
SPLIT_SEED = 43
CASE_SEED = 42
SEED = 42
EDIT_BUDGETS = (1, 2, 3)
MAX_EDITS = 3
FOLD_BUDGET = 128
BRANCH_LIMIT = 12
BEAM_WIDTH = 4
PROPOSAL_CAP = 2048
OFFLINE_TIMEOUT_S = 30
APP_TIMEOUT_S = 10
SELECTED_METHOD = None  # only after development comparison


def get_config() -> dict:
    """Return a JSON-serializable dictionary of current settings."""
    return {
        "PRIMARY_RANGE": list(PRIMARY_RANGE),
        "VALID_BASES": sorted(VALID_BASES),
        "VALID_PAIRS": sorted(VALID_PAIRS),
        "TEMPERATURE": TEMPERATURE,
        "DANGLES": DANGLES,
        "SPLIT_SEED": SPLIT_SEED,
        "CASE_SEED": CASE_SEED,
        "SEED": SEED,
        "EDIT_BUDGETS": list(EDIT_BUDGETS),
        "MAX_EDITS": MAX_EDITS,
        "FOLD_BUDGET": FOLD_BUDGET,
        "BRANCH_LIMIT": BRANCH_LIMIT,
        "BEAM_WIDTH": BEAM_WIDTH,
        "PROPOSAL_CAP": PROPOSAL_CAP,
        "OFFLINE_TIMEOUT_S": OFFLINE_TIMEOUT_S,
        "APP_TIMEOUT_S": APP_TIMEOUT_S,
        "SELECTED_METHOD": SELECTED_METHOD,
    }


def hash_config(config_dict: dict | None = None) -> str:
    """Compute canonical SHA-256 hash of configuration settings."""
    payload = config_dict if config_dict is not None else get_config()
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
