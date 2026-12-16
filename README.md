# LCK Draft Predictor

A local tool that predicts the next pick or ban in a League of Legends pro draft (LCK). You enter each ban and pick as it happens in a browser UI. For each team, it shows the six champions that team is most likely to pick or ban next.

Predictions come from LightGBM models trained on [Oracle's Elixir](https://oracleselixir.com/) match data. Recent games count more than older ones, and the models take into account each team's and player's history and the roles still open in the current draft.

## Requirements

- Python 3.10+
- The packages in `requirements.txt` (pandas, numpy, scikit-learn, lightgbm, pyarrow, joblib, fastapi, uvicorn)

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

Data and trained models are not in the repo (see `.gitignore`), so build them once before running the server. **Run every command from the repo root**, because all paths are relative to it.

1. **Get the data.** Download the yearly match data CSVs from Oracle's Elixir, for example `2025_LoL_esports_match_data_from_OraclesElixir.csv`. Put them in `data/raw/`. Every `*.csv` in that folder is used.

2. **Build the dataset.**
   ```bash
   python src/build_action_dataset.py
   ```
   This writes `data/processed/lck_draft_actions.parquet`.

3. **Train the models.**
   ```bash
   python src/train_final_models.py
   ```
   This writes `models/ban1.txt`, `ban2.txt`, `pick1.txt`, `pick2.txt` and `models/state.joblib`.

4. **Run the server.**
   ```bash
   uvicorn serve:app --reload --app-dir src
   ```
   Then open <http://127.0.0.1:8000/>.

Champion icons are already committed in `static/icons/`. When a new champion appears in the data, run `python src/fetch_champion_icons.py` to fetch the missing icons.

## Using the UI

1. Choose the blue team, the red team and which side has first pick, then click **Start Draft**.
2. Click champions in the grid (grouped by role) in the order they're banned or picked. The status bar shows whose turn it is, and that slot is highlighted on the team board.
3. Each side's panel shows its top six predictions for its own next action. Those champions are also highlighted in the grid.
4. Use **Undo last action** to fix a misclick, or **New draft** to start over.

You don't need to enter the role of a pick. The tool assumes the champion plays whichever open role it has been played in most in LCK.

The server keeps one draft in memory. It's a personal tool for following one draft at a time, not a multi-user service.

## Project layout

```
src/
  inspect_data.py          Step 1: print a raw CSV's columns and a sample game
  build_action_dataset.py  Step 2: raw CSVs -> one row per draft action (20 per game)
  baseline_model.py        Step 3: frequency baselines (flat and recency-weighted)
  pick_ban_model.py        Step 4: the real model, with feature code and a backtest
  train_final_models.py    Step 5: train on all games and save models and state
  fetch_champion_icons.py  Step 6a: download champion icons from Riot Data Dragon
  serve.py                 Step 6: FastAPI server for the draft UI
static/                    Front end (index.html, app.js, style.css, icons/)
data/raw/                  Oracle's Elixir CSVs (not committed)
data/processed/            Built parquet dataset (not committed)
models/                    Trained models and state (not committed)
```

## How it works

### Draft order

Pro drafts follow a fixed order of 20 actions. The team with first pick (the "leader") leads phase 1 and the other team leads phase 2:

| Phase | Actions | Order |
|---|---|---|
| Ban phase 1 | 6 | leader, other, leader, other, leader, other |
| Pick phase 1 | 6 | leader, other, other, leader, leader, other |
| Ban phase 2 | 4 | other, leader, other, leader |
| Pick phase 2 | 4 | other, leader, leader, other |

Oracle's Elixir records each team's own `ban1`–`ban5` and `pick1`–`pick5` along with a `firstPick` flag. `build_action_dataset.py` combines the two to recover the actual order of all 20 actions. The server uses the same schedule (`DRAFT_SCHEDULE`) to work out whose turn it is.

### Scoring candidates

The models don't pick one champion out of about 170 directly. Instead, every champion still available gets a score for "is this the next pick or ban?" from a binary classifier. With limited LCK data, describing each champion by its stats instead of its name lets the model handle champions it has rarely seen.

There are four models: **ban phase 1, ban phase 2, pick phase 1 and pick phase 2**. Bans are mostly about denying the opponent and picks about what a team plays well. Phase 2 can react to what has already been revealed, while phase 1 can't.

### Features

| Feature | Meaning |
|---|---|
| `global_pick_w`, `global_ban_w` | How often the champion is picked or banned across the LCK |
| `own_pick_w`, `own_ban_w` | This team's history with the champion |
| `opp_pick_w`, `opp_ban_w` | The opponent's history with it, i.e. how much a ban would deny them |
| `own_roster_pick_w`, `opp_roster_pick_w` | Highest pick history of any player on each roster, which follows players when they change teams |
| `own_role_fit`, `opp_role_fit` | Share of the champion's games played in a role that team still has open in this draft |
| `order`, `team_slot`, `side_blue`, `team_leader` | Where the action falls in the draft |

- **Recent games count more.** Every history count halves every **45 days** (`HALFLIFE_DAYS`). A game's features only use games played before it.
- **Higher history never lowers a score.** All history and role-fit features have a monotone constraint, so more history or a better role fit can't make a champion less likely.
- **Role fit instead of matchup stats.** Role fit is used instead of champion-vs-champion stats, which would be too sparse with only LCK data.

### Backtesting vs. live serving

- **Backtesting:** `baseline_model.py` and `pick_ban_model.py` train on the oldest 80% of games and score the newest 20%. They report top-1, top-3 and top-5 accuracy. Run them to check whether a change helps:
  ```bash
  python src/baseline_model.py
  python src/pick_ban_model.py
  ```
- **Live serving:** `train_final_models.py` trains on every game. It also saves a snapshot of the current stats with each team's latest roster.
- **Data gets stale.** The snapshot is decayed forward from the last game in the data to the day you train, so old data counts for less. **Retrain after adding new data.**

## Data and credits

- Match data: [Oracle's Elixir](https://oracleselixir.com/) by Tim Sevenhuysen.
- Champion icons: Riot Games [Data Dragon](https://developer.riotgames.com/docs/lol#data-dragon).

This project isn't endorsed by Riot Games and doesn't reflect the views of Riot Games or anyone officially involved in producing or managing League of Legends.
