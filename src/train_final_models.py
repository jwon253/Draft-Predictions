"""
Step 5: persist final models + "as of today" feature state for live serving.

Everything up to now (baseline_model.py, pick_ban_model.py) exists to
BACKTEST -- train on older games, score on held-out newer ones, to answer
"is this approach any good." Live serving is a different job: train on
EVERY available game (no held-out split -- there's no reason to withhold
data from the model that'll actually be used), and instead of computing
features "as of each historical game's date" the way build_candidate_rows
does, compute one snapshot that represents "everything we know right now."

Two details that don't show up in the backtest path:
  - the last snapshot compute_game_snapshots produces is only current as
    of the LAST recorded game's date. If today's date is later than that
    (which it always will be -- data collection lags), decay it forward
    one more time before saving, so a stale dataset degrades gracefully
    (predictions lean back toward "globally strong" as data goes stale)
    instead of silently treating week-old data as still-fresh.
  - "current roster" per team = the most recent game's lineup on file,
    not every player who's ever appeared for that team.

Usage:
    python src/train_final_models.py
Writes models/{ban1,ban2,pick1,pick2}.txt (LightGBM boosters) and
models/state.joblib (feature state + rosters + champion/team lists).
"""

from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd

from pick_ban_model import (
    FEATURE_COLS, HALFLIFE_DAYS, MONOTONE_CONSTRAINTS,
    build_candidate_rows, compute_game_snapshots, compute_rosters, prep_actions,
)

DATA_PATH = Path("data/processed/lck_draft_actions.parquet")
MODELS_DIR = Path("models")
PHASE_GROUPS = {
    "ban1": ("ban", "ban1"),
    "ban2": ("ban", "ban2"),
    "pick1": ("pick", "pick1"),
    "pick2": ("pick", "pick2"),
}


def fit_final(candidates: pd.DataFrame, action_type: str, phase: str) -> lgb.LGBMClassifier:
    subset = candidates[(candidates["action_type"] == action_type) & (candidates["phase"] == phase)]
    model = lgb.LGBMClassifier(
        n_estimators=300, num_leaves=31, learning_rate=0.05,
        min_child_samples=15, random_state=0, verbosity=-1,
        monotone_constraints=MONOTONE_CONSTRAINTS,
    )
    model.fit(subset[FEATURE_COLS], subset["label"])
    return model


def latest_rosters(actions: pd.DataFrame) -> dict:
    """{teamname: [playername x5]} -- the most recent game's lineup.
    Games are processed oldest-to-newest so later ones overwrite earlier
    ones, leaving each team's most current known roster."""
    picks = actions[actions["action_type"] == "pick"].sort_values("date")
    latest = {}
    for (_, _), group in picks.groupby(["gameid", "side"], sort=False):
        latest[group["teamname"].iloc[0]] = group["playername"].tolist()
    return latest


def main() -> None:
    actions = pd.read_parquet(DATA_PATH)
    actions = prep_actions(actions)
    snapshots, final_state, last_date = compute_game_snapshots(actions, HALFLIFE_DAYS)
    rosters = compute_rosters(actions)

    champion_universe = sorted(actions["champion"].unique())
    candidates = build_candidate_rows(actions, champion_universe, snapshots, rosters)
    print(f"Training on {len(candidates):,} candidate rows from {actions['gameid'].nunique()} games")

    MODELS_DIR.mkdir(exist_ok=True)
    for name, (action_type, phase) in PHASE_GROUPS.items():
        model = fit_final(candidates, action_type, phase)
        model.booster_.save_model(str(MODELS_DIR / f"{name}.txt"))
        print(f"  saved {name}.txt")

    now = pd.Timestamp.now()
    elapsed_days = max(0.0, (now - last_date).total_seconds() / 86400)
    decay = 0.5 ** (elapsed_days / HALFLIFE_DAYS)
    global_pick, global_ban, team_pick, team_ban, player_pick, champ_role = final_state

    state = {
        "global_pick": {k: v * decay for k, v in global_pick.items()},
        "global_ban": {k: v * decay for k, v in global_ban.items()},
        "team_pick": {k: v * decay for k, v in team_pick.items()},
        "team_ban": {k: v * decay for k, v in team_ban.items()},
        "player_pick": {k: v * decay for k, v in player_pick.items()},
        "champ_role": {k: v * decay for k, v in champ_role.items()},
        "rosters": latest_rosters(actions),
        "champion_universe": champion_universe,
        "teams": sorted(actions["teamname"].unique()),
        "as_of": str(now.date()),
        "last_game_date": str(last_date.date()),
        "halflife_days": HALFLIFE_DAYS,
    }
    joblib.dump(state, MODELS_DIR / "state.joblib")
    print(f"Saved state as of {state['as_of']} (last game: {state['last_game_date']}, "
          f"decay factor {decay:.3f}, {len(state['teams'])} teams)")


if __name__ == "__main__":
    main()
