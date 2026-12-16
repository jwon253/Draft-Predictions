"""
Step 4: the real v1 model.

Framing decision: predicting "which of ~170 champions" as a single
multiclass softmax would need to learn 170 sparse output classes from
~19,700 actions -- not enough signal per class. Instead this reframes the
problem as CANDIDATE SCORING: one row per (action, candidate champion)
still available at that point, binary label = "was this the one chosen",
trained with a single binary classifier. This is the standard trick for
"pick one of many items" problems with limited data -- it turns champion
identity into a set of *features* of the row (its historical pick/ban
rates) rather than an output class, so the model can generalize to a
champion it saw rarely, as long as its stats look like similar champions'.

Two separate models (ban vs pick): denial-driven bans and comfort-driven
picks are different decisions, conditioning on different signals, so one
model trying to learn both at once would blur that distinction.

Features are computed with the same walk-forward, recency-decayed
discipline as the baseline (src/baseline_model.py) -- every action's
features only look at games strictly before it, weighted by an
exponential half-life. Concretely this uses a streaming accumulator:
process games in date order, decay all running totals by elapsed time,
read off "as of now" feature values for that game's 20 actions (all share
one snapshot -- what happens mid-draft shouldn't retroactively change a
historical popularity prior), then add that game's own actions into the
accumulator for future games to see.

  global_pick_w / global_ban_w   -- how popular/feared this champion is
                                     right now, across all of LCK
  own_pick_w    / own_ban_w      -- this team's own history with it
  opp_pick_w    / opp_ban_w      -- the OPPONENT's history with it, i.e.
                                     "how much would banning this deny them"

Player pool addition: team-level history is a weak proxy for "can this team
actually play this champion" -- pro picks are driven by which specific
PLAYER is comfortable on it, and that comfort travels with the player
across team changes/substitutions. For each action, look up the roster
(the 5 playernames who actually played that side that game -- public
knowledge before the draft in reality, so not leakage) and take the MAX
of each roster player's own recency-weighted history with the candidate:

  own_roster_pick_w  -- best-comfort of OUR roster on this candidate
  opp_roster_pick_w  -- best-comfort of THEIR roster on this candidate,
                        i.e. a sharper denial signal for bans than the
                        team-level opp_pick_w alone

Revealed-state addition: everything above ignores what's already happened
EARLIER IN THIS SAME GAME. Real drafts are reactive -- you don't pick a
6th jungler, and you deny the champion that fits the enemy's one obvious
remaining role. This is genuinely new information (not a rehash of a
previous feature) and, importantly, doesn't need more data to compute: a
team's revealed picks and their positions are 100% known, same-game state
at prediction time, not a historical estimate.

Went with ROLE-FIT rather than raw pairwise champion-vs-champion synergy/
counter stats: with 147 champions there are ~10,700 unordered pairs and
only ~19,700 actions total, so most pairs would have 0-1 historical
co-occurrences -- too sparse to trust in an LCK-only dataset (a bigger
reason to prefer role-fit here specifically, given the project's own
decision to not pull in other regions for more volume). Role-fit only
needs a per-CHAMPION role distribution, which is well-estimated even at
this data size.

  own_role_fit  -- what fraction of this candidate's historical playtime
                    was in a role OUR team hasn't filled yet this game
  opp_role_fit  -- same, for the OPPONENT's still-open roles (their
                    obvious remaining need -- the sharpest denial signal
                    for phase-2 bans, once their first picks are revealed)

Both are ~1.0 (uninformative) during ban phase 1, before anyone has
picked -- that's correct, not a bug: there's no revealed state yet.

Usage:
    python src/pick_ban_model.py
"""

from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from baseline_model import Scoreboard, time_split

DATA_PATH = Path("data/processed/lck_draft_actions.parquet")
HALFLIFE_DAYS = 45
# side/team_role are plain 0/1 floats, not pandas "category" dtype: models get
# saved to disk and reloaded elsewhere (exported to JSON for the browser by
# src/export_web_model.py), and a category's internal code mapping isn't
# guaranteed to survive that trip, while
# a 0/1 float always means the same thing. `phase` is dropped entirely -- once
# ban/pick are each split into phase-specific sub-models (see run_phase_split)
# it's constant within any single model, so it's dead weight, not a feature.
FEATURE_COLS = [
    "order", "team_slot", "side_blue", "team_leader",
    "global_pick_w", "global_ban_w",
    "own_pick_w", "own_ban_w",
    "opp_pick_w", "opp_ban_w",
    "own_roster_pick_w", "opp_roster_pick_w",
    "own_role_fit", "opp_role_fit",
]
ROLES = ("top", "jng", "mid", "bot", "sup")
# order, team_slot, side_blue, team_leader: no clear monotonic relationship
# (structural, not a strength signal)
# every weighted-count / fit feature: domain knowledge says higher history (or a
# better role fit) should never make a candidate LESS likely, so constrain trees to
# respect that instead of hoping they discover it from a few thousand examples
MONOTONE_CONSTRAINTS = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]


def prep_actions(actions: pd.DataFrame) -> pd.DataFrame:
    actions = actions.copy()
    actions["date"] = pd.to_datetime(actions["date"])
    actions["team_slot"] = actions.groupby(["gameid", "side", "action_type"]).cumcount() + 1

    opponent = (
        actions[["gameid", "side", "teamname"]]
        .drop_duplicates()
        .rename(columns={"side": "opp_side", "teamname": "opponent"})
    )
    actions = actions.merge(
        opponent, left_on=["gameid"], right_on=["gameid"]
    )
    actions = actions[actions["side"] != actions["opp_side"]].drop(columns="opp_side")
    return actions.sort_values(["date", "gameid", "order"]).reset_index(drop=True)


def compute_rosters(actions: pd.DataFrame) -> dict:
    """{(gameid, side): [playername, ...]} -- the 5 players who played that
    side that game. Derived post-hoc from the pick rows here, but this is
    public roster info known before the draft in reality, not a leak."""
    return (
        actions[actions["action_type"] == "pick"]
        .groupby(["gameid", "side"])["playername"]
        .apply(list)
        .to_dict()
    )


def compute_game_snapshots(actions: pd.DataFrame, halflife_days: float):
    """Walk forward through games in date order, decaying running totals.
    Returns (snapshots, final_state, last_date):
      snapshots  -- {gameid: (global_pick, global_ban, team_pick, team_ban,
                     player_pick, champ_role)}, each a COPY of the accumulator
                     as it stood immediately BEFORE that game's own actions
                     were folded in -- i.e. what a model predicting live, at
                     that exact moment, would have known.
      final_state -- the same 6-tuple after the LAST game has been folded
                     in, i.e. everything this dataset knows as of today.
                     Used for live serving (see src/train_final_models.py),
                     not for backtesting.
      last_date  -- the last game's date, so the caller can decay
                     final_state forward to the actual present day before
                     using it live.
    """
    global_pick, global_ban = defaultdict(float), defaultdict(float)
    team_pick, team_ban = defaultdict(float), defaultdict(float)
    player_pick = defaultdict(float)
    champ_role = defaultdict(float)  # (champion, position) -> weighted count
    ref_date = None

    snapshots = {}
    for gameid, game in actions.groupby("gameid", sort=False):
        game_date = game["date"].iloc[0]

        if ref_date is not None:
            elapsed_days = (game_date - ref_date).total_seconds() / 86400
            decay = 0.5 ** (elapsed_days / halflife_days)
            for d in (global_pick, global_ban, team_pick, team_ban, player_pick, champ_role):
                for k in list(d.keys()):
                    d[k] *= decay

        snapshots[gameid] = (
            dict(global_pick), dict(global_ban), dict(team_pick), dict(team_ban),
            dict(player_pick), dict(champ_role),
        )

        for row in game.itertuples():
            if row.action_type == "pick":
                global_pick[row.champion] += 1.0
                team_pick[(row.teamname, row.champion)] += 1.0
                player_pick[(row.playername, row.champion)] += 1.0
                champ_role[(row.champion, row.position)] += 1.0
            else:
                global_ban[row.champion] += 1.0
                team_ban[(row.teamname, row.champion)] += 1.0

        ref_date = game_date

    final_state = (
        dict(global_pick), dict(global_ban), dict(team_pick), dict(team_ban),
        dict(player_pick), dict(champ_role),
    )
    return snapshots, final_state, ref_date


def role_fit(champ_role: dict, candidate: str, open_roles: set) -> float:
    """Fraction of `candidate`'s historical playtime spent in a role that's
    still open. No history at all -> neutral (proportional to how many
    roles are open) rather than 0, so an unseen champion isn't punished
    the same as one confirmed to always play a filled role."""
    if not open_roles:
        return 1.0
    total = sum(champ_role.get((candidate, r), 0.0) for r in ROLES)
    if total == 0.0:
        return len(open_roles) / len(ROLES)
    return sum(champ_role.get((candidate, r), 0.0) for r in open_roles) / total


def candidate_features(candidate: str, teamname: str, opponent: str,
                        own_roster: list, opp_roster: list,
                        own_open: set, opp_open: set,
                        global_pick: dict, global_ban: dict, team_pick: dict, team_ban: dict,
                        player_pick: dict, champ_role: dict) -> dict:
    """The numeric features for one (action, candidate) pair, used by
    build_candidate_rows for both training and backtesting. The browser
    version re-implements this in static/predictor.js: change both together."""
    return {
        "global_pick_w": global_pick.get(candidate, 0.0),
        "global_ban_w": global_ban.get(candidate, 0.0),
        "own_pick_w": team_pick.get((teamname, candidate), 0.0),
        "own_ban_w": team_ban.get((teamname, candidate), 0.0),
        "opp_pick_w": team_pick.get((opponent, candidate), 0.0),
        "opp_ban_w": team_ban.get((opponent, candidate), 0.0),
        "own_roster_pick_w": max((player_pick.get((p, candidate), 0.0) for p in own_roster), default=0.0),
        "opp_roster_pick_w": max((player_pick.get((p, candidate), 0.0) for p in opp_roster), default=0.0),
        "own_role_fit": role_fit(champ_role, candidate, own_open),
        "opp_role_fit": role_fit(champ_role, candidate, opp_open),
    }


def build_candidate_rows(actions: pd.DataFrame, champion_universe: list,
                          snapshots: dict, rosters: dict) -> pd.DataFrame:
    """One row per (action, still-available candidate champion), with each
    candidate's OWN historical stats -- not the stats of whichever champion
    actually ended up chosen -- looked up from that game's snapshot."""
    records = []
    for gameid, game in actions.groupby("gameid", sort=False):
        game = game.sort_values("order")
        global_pick, global_ban, team_pick, team_ban, player_pick, champ_role = snapshots[gameid]
        used = set()
        filled_roles = {"Blue": set(), "Red": set()}  # same-game state, updated as picks land
        for row in game.itertuples():
            opp_side = "Red" if row.side == "Blue" else "Blue"
            own_roster = rosters.get((gameid, row.side), [])
            opp_roster = rosters.get((gameid, opp_side), [])
            own_open = set(ROLES) - filled_roles[row.side]
            opp_open = set(ROLES) - filled_roles[opp_side]
            for candidate in champion_universe:
                if candidate in used:
                    continue
                feats = candidate_features(
                    candidate, row.teamname, row.opponent, own_roster, opp_roster, own_open, opp_open,
                    global_pick, global_ban, team_pick, team_ban, player_pick, champ_role,
                )
                records.append({
                    "gameid": gameid, "order": row.order, "action_type": row.action_type,
                    "phase": row.phase,
                    "side_blue": 1.0 if row.side == "Blue" else 0.0,
                    "team_leader": 1.0 if row.team_role == "leader" else 0.0,
                    "team_slot": row.team_slot,
                    **feats,
                    "candidate": candidate,
                    "label": int(candidate == row.champion),
                })
            used.add(row.champion)
            if row.action_type == "pick":
                filled_roles[row.side].add(row.position)
    return pd.DataFrame(records)


def train_group(candidates: pd.DataFrame, mask: pd.Series, train_ids: set, test_ids: set):
    """Fit one model on the rows selected by `mask` and return (model, ranks)
    where ranks[i] is the actual champion's rank (or None if it fell outside
    the ranking) for the i-th test action in this group."""
    subset = candidates[mask]
    train_df = subset[subset["gameid"].isin(train_ids)]
    test_df = subset[subset["gameid"].isin(test_ids)].copy()

    model = lgb.LGBMClassifier(
        n_estimators=300, num_leaves=31, learning_rate=0.05,
        min_child_samples=15, random_state=0, verbosity=-1,
        monotone_constraints=MONOTONE_CONSTRAINTS,
    )
    model.fit(train_df[FEATURE_COLS], train_df["label"])

    test_df["score"] = model.predict_proba(test_df[FEATURE_COLS])[:, 1]
    ranks = []
    for _, group in test_df.groupby(["gameid", "order"]):
        ranked = group.sort_values("score", ascending=False)["candidate"].tolist()
        actual = group.loc[group["label"] == 1, "candidate"].iloc[0]
        ranks.append(ranked.index(actual) + 1 if actual in ranked else None)
    return model, ranks


def main() -> None:
    actions = pd.read_parquet(DATA_PATH)
    actions = prep_actions(actions)
    snapshots, _, _ = compute_game_snapshots(actions, HALFLIFE_DAYS)
    rosters = compute_rosters(actions)

    train_ids, test_ids = time_split(actions)
    champion_universe = sorted(actions["champion"].unique())
    print(f"Champion universe: {len(champion_universe)}")

    candidates = build_candidate_rows(actions, champion_universe, snapshots, rosters)
    print(f"Candidate rows: {len(candidates):,}")

    # Phase 1 (pre-reveal, driven by raw strength/flex value) and phase 2
    # (post-reveal, can react to what's now on the board -- role_fit stops
    # being a constant 1.0) are different decisions within both bans and
    # picks -- lumping them into one model dilutes whatever phase-2-specific
    # signal it could otherwise learn. Splitting both the same way.
    run_phase_split(candidates, "ban", ("ban1", "ban2"), train_ids, test_ids)
    run_phase_split(candidates, "pick", ("pick1", "pick2"), train_ids, test_ids)


def run_phase_split(candidates: pd.DataFrame, action_type: str, phases: tuple,
                     train_ids: set, test_ids: set) -> Scoreboard:
    combined = Scoreboard()
    for phase in phases:
        mask = (candidates["action_type"] == action_type) & (candidates["phase"] == phase)
        model, ranks = train_group(candidates, mask, train_ids, test_ids)
        group_board = Scoreboard()
        for rank in ranks:
            group_board.record(action_type, rank)
            combined.record(action_type, rank)
        print(f"\n--- {phase} model ---")
        group_board.report()
        importances = pd.Series(model.feature_importances_, index=FEATURE_COLS)
        print("  top features:", ", ".join(importances.sort_values(ascending=False).head(4).index))

    print(f"\n--- combined {action_type} ({' + '.join(phases)} models) ---")
    combined.report()
    return combined


if __name__ == "__main__":
    main()
