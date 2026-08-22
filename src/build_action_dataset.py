"""
Step 2: reshape raw Oracle's Elixir rows (one row per player/team per game)
into one row per draft action (20 rows per game: 10 bans + 10 picks, in the
true chronological order they happened).

The pro draft format is fixed regardless of who's on blue/red side:
  Ban phase 1  (6 actions): leader, other, leader, other, leader, other
  Pick phase 1 (6 actions): leader, other, other, leader, leader, other
  Ban phase 2  (4 actions): other, leader, other, leader
  Pick phase 2 (4 actions): other, leader, leader, other

"leader" = the team with firstPick == 1 for that game (leads phase 1,
i.e. bans/picks first). "other" leads phase 2. Oracle's Elixir gives each
team's own ban1..ban5 / pick1..pick5 (that team's sequential order within
its own actions) plus the firstPick flag -- combining the two lets us
recover which global slot (1-20) each action actually happened in.

Usage:
    python src/build_action_dataset.py
Reads every *.csv in data/raw/, filters to league == LCK, writes
data/processed/lck_draft_actions.parquet
"""

from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/lck_draft_actions.parquet")

# (global_order, phase, leader_or_other, action_type, team_slot)
DRAFT_SCHEDULE = [
    (1, "ban1", "leader", "ban", 1),
    (2, "ban1", "other", "ban", 1),
    (3, "ban1", "leader", "ban", 2),
    (4, "ban1", "other", "ban", 2),
    (5, "ban1", "leader", "ban", 3),
    (6, "ban1", "other", "ban", 3),
    (7, "pick1", "leader", "pick", 1),
    (8, "pick1", "other", "pick", 1),
    (9, "pick1", "other", "pick", 2),
    (10, "pick1", "leader", "pick", 2),
    (11, "pick1", "leader", "pick", 3),
    (12, "pick1", "other", "pick", 3),
    (13, "ban2", "other", "ban", 4),
    (14, "ban2", "leader", "ban", 4),
    (15, "ban2", "other", "ban", 5),
    (16, "ban2", "leader", "ban", 5),
    (17, "pick2", "other", "pick", 4),
    (18, "pick2", "leader", "pick", 4),
    (19, "pick2", "leader", "pick", 5),
    (20, "pick2", "other", "pick", 5),
]


def load_raw() -> pd.DataFrame:
    frames = []
    for path in sorted(RAW_DIR.glob("*.csv")):
        frames.append(pd.read_csv(path, low_memory=False))
    if not frames:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR}")
    return pd.concat(frames, ignore_index=True)


def build_actions(df: pd.DataFrame) -> pd.DataFrame:
    df = df[(df["league"] == "LCK") & (df["datacompleteness"] == "complete")]

    team_rows = df[df["position"] == "team"].copy()
    player_rows = df[df["position"] != "team"].copy()

    actions = []
    for gameid, game_teams in team_rows.groupby("gameid"):
        if len(game_teams) != 2:
            continue  # incomplete game record, skip

        leader = game_teams[game_teams["firstPick"] == 1]
        other = game_teams[game_teams["firstPick"] == 0]
        if len(leader) != 1 or len(other) != 1:
            continue  # ambiguous/missing firstPick, skip
        leader = leader.iloc[0]
        other = other.iloc[0]

        meta = {
            "gameid": gameid,
            "league": leader["league"],
            "date": leader["date"],
            "patch": leader["patch"],
        }

        for order, phase, role, action_type, slot in DRAFT_SCHEDULE:
            team_row = leader if role == "leader" else other
            col = f"{action_type}{slot}"
            champion = team_row[col]
            if pd.isna(champion):
                continue  # some early-patch games have fewer than 5 bans

            row = {
                **meta,
                "order": order,
                "phase": phase,
                "action_type": action_type,
                "side": team_row["side"],
                "teamname": team_row["teamname"],
                "team_role": role,  # leader = had first pick this game
                "champion": champion,
            }

            if action_type == "pick":
                match = player_rows[
                    (player_rows["gameid"] == gameid)
                    & (player_rows["side"] == team_row["side"])
                    & (player_rows["champion"] == champion)
                ]
                if len(match) == 1:
                    row["playername"] = match.iloc[0]["playername"]
                    row["position"] = match.iloc[0]["position"]

            actions.append(row)

    return pd.DataFrame(actions)


def main() -> None:
    raw = load_raw()
    actions = build_actions(raw)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    actions.to_parquet(OUT_PATH, index=False)

    n_games = actions["gameid"].nunique()
    print(f"Built {len(actions):,} actions across {n_games:,} LCK games")
    print(f"Wrote {OUT_PATH}")
    print()
    print("Sample game:")
    sample_gameid = actions["gameid"].iloc[0]
    cols = ["order", "phase", "action_type", "side", "teamname", "champion", "playername"]
    cols = [c for c in cols if c in actions.columns]
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(actions[actions["gameid"] == sample_gameid][cols].to_string(index=False))


if __name__ == "__main__":
    main()
