"""
Step 7: export the trained models + feature state as JSON for the browser
version of the app (static/predictor.js), so the hosted site needs no
Python server at all.

Run this after every train_final_models.py, then commit static/model/.

  static/model/models.json -- the four LightGBM boosters as flat arrays.
      Each tree is stored LightGBM-style: internal nodes are indexed
      0..n-1, and a child index < 0 means leaf ~index (i.e. -1 - index).
      Per node: split feature index, threshold, decision_type bitfield
      (bit 1 = default_left, bits 2-3 = missing type: 0 none, 1 zero,
      2 NaN). Scoring = sum of leaf values -> sigmoid, exactly what
      lgb.Booster.predict returns for the binary objective.
  static/model/state.json -- state.joblib with its tuple keys turned into
      nested objects ({team: {champion: weight}}), since JSON keys must
      be strings.

Usage:
    python src/export_web_model.py
"""

import json
from pathlib import Path

import joblib
import lightgbm as lgb

from pick_ban_model import FEATURE_COLS, ROLES

MODELS_DIR = Path("models")
OUT_DIR = Path("static/model")
PHASES = ("ban1", "ban2", "pick1", "pick2")


def flatten_tree(root: dict) -> dict:
    """Walk one dump_model() tree into parallel arrays (see module docstring)."""
    if "leaf_value" in root:  # single-leaf tree, no splits at all
        return {"feature": [], "threshold": [], "decision": [], "left": [], "right": [],
                "leaf": [root["leaf_value"]]}

    tree = {"feature": [], "threshold": [], "decision": [], "left": [], "right": [], "leaf": []}

    def visit(node: dict) -> int:
        if "leaf_value" in node:
            tree["leaf"].append(node["leaf_value"])
            return -len(tree["leaf"])  # leaf i is stored as -(i + 1)

        if node["decision_type"] != "<=":
            raise ValueError(f"Unsupported decision_type {node['decision_type']!r} (categorical split?)")
        idx = len(tree["feature"])
        tree["feature"].append(node["split_feature"])
        tree["threshold"].append(node["threshold"])
        missing = {"None": 0, "Zero": 1, "NaN": 2}[node["missing_type"]]
        tree["decision"].append((2 if node["default_left"] else 0) | (missing << 2))
        tree["left"].append(None)
        tree["right"].append(None)
        tree["left"][idx] = visit(node["left_child"])
        tree["right"][idx] = visit(node["right_child"])
        return idx

    visit(root)
    return tree


def export_booster(booster: lgb.Booster) -> dict:
    dump = booster.dump_model()
    if dump["feature_names"] != FEATURE_COLS:
        raise ValueError(f"Model features {dump['feature_names']} don't match FEATURE_COLS")
    if not dump["objective"].startswith("binary"):
        raise ValueError(f"Expected a binary objective, got {dump['objective']!r}")
    sigmoid = float(dump["objective"].split("sigmoid:")[1]) if "sigmoid:" in dump["objective"] else 1.0
    return {
        "sigmoid": sigmoid,
        "trees": [flatten_tree(t["tree_structure"]) for t in dump["tree_info"]],
    }


def nest(pairs: dict) -> dict:
    """{(a, b): w} -> {a: {b: w}}"""
    out = {}
    for (a, b), w in pairs.items():
        out.setdefault(a, {})[b] = w
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    models = {
        "feature_cols": FEATURE_COLS,
        "phases": {
            name: export_booster(lgb.Booster(model_file=str(MODELS_DIR / f"{name}.txt")))
            for name in PHASES
        },
    }
    with open(OUT_DIR / "models.json", "w", encoding="utf-8") as f:
        json.dump(models, f, separators=(",", ":"), allow_nan=False)

    s = joblib.load(MODELS_DIR / "state.joblib")
    state = {
        "roles": list(ROLES),
        "global_pick": s["global_pick"],
        "global_ban": s["global_ban"],
        "team_pick": nest(s["team_pick"]),
        "team_ban": nest(s["team_ban"]),
        "player_pick": nest(s["player_pick"]),
        "champ_role": nest(s["champ_role"]),
        "rosters": s["rosters"],
        "champion_universe": s["champion_universe"],
        "teams": s["teams"],
        "as_of": s["as_of"],
        "last_game_date": s["last_game_date"],
        "halflife_days": s["halflife_days"],
    }
    with open(OUT_DIR / "state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

    for name in ("models.json", "state.json"):
        print(f"Wrote {OUT_DIR / name} ({(OUT_DIR / name).stat().st_size / 1024:,.0f} KB)")


if __name__ == "__main__":
    main()
