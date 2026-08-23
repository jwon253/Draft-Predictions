"""
Step 6: local server for the manual-entry overlay UI shell.

Loads the models + state.joblib built by train_final_models.py once at
startup, then serves ONE in-process draft session -- this is a personal
local tool for one person watching one draft at a time, not a multi-user
service, so a single global session is the right amount of complexity.

Turn order comes from the exact same fixed schedule used to build the
training data (src/build_action_dataset.py's DRAFT_SCHEDULE): given which
side has firstPick, the schedule deterministically says which side/phase/
team_slot every one of the 20 actions is. The server just walks through it
as champions get submitted, and always reports each side's top-6 for
their OWN next action (using state as it stands right now -- it can't see
what the other side will do before then, same as a human watching would
have to guess).

Role for a submitted pick isn't asked for explicitly -- inferred as
whichever open role that champion has historically been played in most.
Right almost always in practice (most champions have one dominant pro
role); wrong occasionally for a genuine flex pick, which only nudges the
role-fit features slightly, not worth extra UI friction for.

Usage:
    uvicorn serve:app --reload --app-dir src
Then open http://127.0.0.1:8000/
"""

from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from build_action_dataset import DRAFT_SCHEDULE
from pick_ban_model import FEATURE_COLS, ROLES, candidate_features

MODELS_DIR = Path("models")
STATIC_DIR = Path("static")

app = FastAPI()

STATE = joblib.load(MODELS_DIR / "state.joblib")
MODELS = {
    name: lgb.Booster(model_file=str(MODELS_DIR / f"{name}.txt"))
    for name in ("ban1", "ban2", "pick1", "pick2")
}

SESSION = {"blue_team": None, "red_team": None, "first_pick": None, "actions": []}

# One role per champion, for grouping the grid in the UI -- whichever role
# it's actually been played in most in our own LCK data (already tracked in
# champ_role for the role_fit feature), not a hand-typed list. Every
# champion in champion_universe has been picked at least once, so this
# always resolves to something real rather than needing a fallback.
CHAMPION_ROLE = {}
for _champion in STATE["champion_universe"]:
    _scored = [(r, STATE["champ_role"].get((_champion, r), 0.0)) for r in ROLES]
    CHAMPION_ROLE[_champion] = max(_scored, key=lambda t: t[1])[0]


def other_side(side: str) -> str:
    return "Red" if side == "Blue" else "Blue"


def infer_role(champion: str, open_roles: set) -> str:
    if not open_roles:
        return None
    scored = [(r, STATE["champ_role"].get((champion, r), 0.0)) for r in open_roles]
    scored.sort(key=lambda t: -t[1])
    return scored[0][0]


def next_action_for_side(side: str):
    """The earliest schedule entry belonging to `side` that hasn't happened
    yet, or None if that side has no actions left."""
    completed = {a["order"] for a in SESSION["actions"]}
    leader_side = SESSION["first_pick"]
    for order, phase, role, action_type, team_slot in DRAFT_SCHEDULE:
        entry_side = leader_side if role == "leader" else other_side(leader_side)
        if entry_side == side and order not in completed:
            return {"order": order, "phase": phase, "team_role": role,
                    "action_type": action_type, "team_slot": team_slot, "side": side}
    return None


def draft_context():
    """Same-game state derived from SESSION['actions'] so far: which
    champions are used, and which roles each side has already filled."""
    used = {a["champion"] for a in SESSION["actions"]}
    filled = {"Blue": set(), "Red": set()}
    for a in SESSION["actions"]:
        if a["action_type"] == "pick":
            filled[a["side"]].add(a["position"])
    return used, filled


def predict_for(side: str, top_n: int = 6):
    action = next_action_for_side(side)
    if action is None:
        return None

    used, filled = draft_context()
    opp_side = other_side(side)
    teamname = SESSION["blue_team"] if side == "Blue" else SESSION["red_team"]
    opponent = SESSION["blue_team"] if opp_side == "Blue" else SESSION["red_team"]
    own_open = set(ROLES) - filled[side]
    opp_open = set(ROLES) - filled[opp_side]
    own_roster = STATE["rosters"].get(teamname, [])
    opp_roster = STATE["rosters"].get(opponent, [])

    candidates = [c for c in STATE["champion_universe"] if c not in used]
    rows = []
    for c in candidates:
        feats = candidate_features(
            c, teamname, opponent, own_roster, opp_roster, own_open, opp_open,
            STATE["global_pick"], STATE["global_ban"], STATE["team_pick"], STATE["team_ban"],
            STATE["player_pick"], STATE["champ_role"],
        )
        feats["order"] = action["order"]
        feats["team_slot"] = action["team_slot"]
        feats["side_blue"] = 1.0 if side == "Blue" else 0.0
        feats["team_leader"] = 1.0 if action["team_role"] == "leader" else 0.0
        rows.append(feats)

    X = pd.DataFrame(rows)[FEATURE_COLS]
    scores = MODELS[action["phase"]].predict(X)
    ranked = sorted(zip(candidates, scores), key=lambda t: -t[1])[:top_n]
    return {
        "action_type": action["action_type"], "phase": action["phase"],
        "top": [{"champion": c, "score": float(s)} for c, s in ranked],
    }


def full_state():
    if SESSION["first_pick"] is None:
        return {
            "blue_team": None, "red_team": None, "first_pick": None,
            "actions": [], "next_order": None, "on_the_clock": None,
            "used_champions": [], "champion_universe": STATE["champion_universe"],
            "predictions": {"Blue": None, "Red": None},
        }

    n_done = len(SESSION["actions"])
    on_the_clock = None
    if n_done < 20:
        order, phase, role, action_type, team_slot = DRAFT_SCHEDULE[n_done]
        leader_side = SESSION["first_pick"]
        side = leader_side if role == "leader" else other_side(leader_side)
        on_the_clock = {"side": side, "phase": phase, "action_type": action_type, "team_slot": team_slot}

    return {
        "blue_team": SESSION["blue_team"], "red_team": SESSION["red_team"],
        "first_pick": SESSION["first_pick"],
        "actions": SESSION["actions"],
        "next_order": n_done + 1 if n_done < 20 else None,
        "on_the_clock": on_the_clock,
        "used_champions": sorted({a["champion"] for a in SESSION["actions"]}),
        "champion_universe": STATE["champion_universe"],
        "predictions": {"Blue": predict_for("Blue"), "Red": predict_for("Red")},
    }


class StartRequest(BaseModel):
    blue_team: str
    red_team: str
    first_pick: str  # "Blue" or "Red"


class PickRequest(BaseModel):
    champion: str


@app.get("/api/teams")
def get_teams():
    return {"teams": STATE["teams"]}


@app.get("/api/champion_roles")
def get_champion_roles():
    return {"roles": ROLES, "champion_role": CHAMPION_ROLE}


@app.post("/api/draft/start")
def start_draft(req: StartRequest):
    if req.first_pick not in ("Blue", "Red"):
        raise HTTPException(400, "first_pick must be 'Blue' or 'Red'")
    SESSION["blue_team"] = req.blue_team
    SESSION["red_team"] = req.red_team
    SESSION["first_pick"] = req.first_pick
    SESSION["actions"] = []
    return full_state()


@app.post("/api/draft/act")
def act(req: PickRequest):
    if SESSION["first_pick"] is None:
        raise HTTPException(400, "Draft hasn't been started yet")
    if len(SESSION["actions"]) >= 20:
        raise HTTPException(400, "Draft is already complete")

    used, filled = draft_context()
    if req.champion not in STATE["champion_universe"]:
        raise HTTPException(400, f"Unknown champion: {req.champion}")
    if req.champion in used:
        raise HTTPException(400, f"{req.champion} is already picked or banned")

    order, phase, role, action_type, team_slot = DRAFT_SCHEDULE[len(SESSION["actions"])]
    leader_side = SESSION["first_pick"]
    side = leader_side if role == "leader" else other_side(leader_side)
    teamname = SESSION["blue_team"] if side == "Blue" else SESSION["red_team"]

    action = {
        "order": order, "phase": phase, "action_type": action_type,
        "side": side, "teamname": teamname, "team_slot": team_slot,
        "champion": req.champion, "position": None,
    }
    if action_type == "pick":
        open_roles = set(ROLES) - filled[side]
        action["position"] = infer_role(req.champion, open_roles)

    SESSION["actions"].append(action)
    return full_state()


@app.post("/api/draft/undo")
def undo():
    if SESSION["actions"]:
        SESSION["actions"].pop()
    return full_state()


@app.get("/api/draft/state")
def get_state():
    return full_state()


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
