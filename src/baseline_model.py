"""
Step 3: naive baseline(s). For a given action, predict champions ranked by
how often they were picked/banned (at that phase) historically, restricted
to champions not yet used earlier in that same game.

Two variants, evaluated side by side:

  flat   -- one frequency table built once from the older 80% of games,
            applied to every test game. Simple, but blind to meta drift.

  recency-weighted, walk-forward -- for each test game, rebuild the
            frequency table from every earlier game (train AND any
            already-passed test games), weighting older games less via
            exponential decay (half-life in days). This is also a more
            honest simulation of real deployment: on any given day you
            only have data up to that day, and recent patches should
            matter more than old ones.

Comparing the two tells us whether recency-weighting is worth the extra
complexity before it gets baked into the real model's features.

Usage:
    python src/baseline_model.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("data/processed/lck_draft_actions.parquet")
TEST_FRACTION = 0.2
TOP_KS = (1, 3, 5)
HALFLIFE_DAYS = 45


def time_split(actions: pd.DataFrame):
    game_dates = actions.groupby("gameid")["date"].first().sort_values()
    n_test = max(1, int(len(game_dates) * TEST_FRACTION))
    train_ids = set(game_dates.index[:-n_test])
    test_ids = set(game_dates.index[-n_test:])
    return train_ids, test_ids


def used_champions_before(game_actions: pd.DataFrame, order: int) -> set:
    return set(game_actions.loc[game_actions["order"] < order, "champion"])


def rank_champion(ranked_list, used: set, actual: str):
    available = [c for c in ranked_list if c not in used]
    return available.index(actual) + 1 if actual in available else None


class Scoreboard:
    def __init__(self):
        self.hits = {"overall": {k: 0 for k in TOP_KS}, "ban": {k: 0 for k in TOP_KS}, "pick": {k: 0 for k in TOP_KS}}
        self.total = {"overall": 0, "ban": 0, "pick": 0}

    def record(self, action_type: str, rank):
        for bucket in ("overall", action_type):
            self.total[bucket] += 1
            for k in TOP_KS:
                if rank is not None and rank <= k:
                    self.hits[bucket][k] += 1

    def report(self):
        for bucket in ("overall", "ban", "pick"):
            n = self.total[bucket]
            if n == 0:
                continue
            accs = ", ".join(f"top{k}={self.hits[bucket][k] / n:.3f}" for k in TOP_KS)
            print(f"  {bucket:8s} n={n:4d}  {accs}")


def flat_baseline(actions: pd.DataFrame, train_ids: set, test_ids: set):
    train = actions[actions["gameid"].isin(train_ids)]
    table = {}
    for (action_type, phase), group in train.groupby(["action_type", "phase"]):
        table[(action_type, phase)] = group["champion"].value_counts().index.tolist()

    board = Scoreboard()
    for gameid in test_ids:
        game_actions = actions[actions["gameid"] == gameid].sort_values("order")
        for _, action in game_actions.iterrows():
            ranked = table.get((action["action_type"], action["phase"]), [])
            used = used_champions_before(game_actions, action["order"])
            rank = rank_champion(ranked, used, action["champion"])
            board.record(action["action_type"], rank)
    return board


def weighted_table(history: pd.DataFrame, as_of, halflife_days: float) -> dict:
    days_since = (as_of - history["date"]).dt.total_seconds() / 86400
    weight = np.power(0.5, days_since / halflife_days)
    weighted = history.assign(weight=weight)

    table = {}
    for (action_type, phase), group in weighted.groupby(["action_type", "phase"]):
        ranked = group.groupby("champion")["weight"].sum().sort_values(ascending=False).index.tolist()
        table[(action_type, phase)] = ranked
    return table


def recency_baseline(actions: pd.DataFrame, test_ids: set, halflife_days: float):
    game_dates = actions.groupby("gameid")["date"].first()
    ordered_test_ids = sorted(test_ids, key=lambda g: game_dates[g])

    board = Scoreboard()
    for gameid in ordered_test_ids:
        as_of = game_dates[gameid]
        history = actions[actions["date"] < as_of]
        table = weighted_table(history, as_of, halflife_days)

        game_actions = actions[actions["gameid"] == gameid].sort_values("order")
        for _, action in game_actions.iterrows():
            ranked = table.get((action["action_type"], action["phase"]), [])
            used = used_champions_before(game_actions, action["order"])
            rank = rank_champion(ranked, used, action["champion"])
            board.record(action["action_type"], rank)
    return board


def main() -> None:
    actions = pd.read_parquet(DATA_PATH)
    actions["date"] = pd.to_datetime(actions["date"])

    train_ids, test_ids = time_split(actions)
    print(f"Train games: {len(train_ids)}  Test games: {len(test_ids)}")

    print("\n--- flat (static, train-only) ---")
    flat_baseline(actions, train_ids, test_ids).report()

    print(f"\n--- recency-weighted, walk-forward (half-life={HALFLIFE_DAYS}d) ---")
    recency_baseline(actions, test_ids, HALFLIFE_DAYS).report()


if __name__ == "__main__":
    main()
