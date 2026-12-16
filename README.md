# LCK Draft Predictor

A web app that predicts the next pick or ban in a League of Legends pro draft (LCK). You enter each ban and pick as it happens. For each team, it shows the six champions that team is most likely to pick or ban next.

The site is fully static and the predictions run in your browser, so it's hosted for free on GitHub Pages with no server behind it.

Predictions come from LightGBM models trained on [Oracle's Elixir](https://oracleselixir.com/) match data. Recent games count more than older ones, and the models take into account each team's and player's history and the roles still open in the current draft.

## Requirements

- Python 3.10+
- The packages in `requirements.txt` (pandas, numpy, scikit-learn, lightgbm, pyarrow, joblib)

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Python is only needed to build the data and train the models. The website itself is plain HTML and JavaScript.

## Quick start

The exported model in `static/model/` is committed, so to just run the site:

```bash
python -m http.server 8000 -d static
```

Then open <http://localhost:8000/>. Opening `index.html` straight from disk won't work, because the browser blocks loading the model files from `file://` URLs.

## Updating the model

Raw data and the trained LightGBM models are not in the repo (see `.gitignore`). **Run every command from the repo root**, because all paths are relative to it.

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

4. **Export the model for the website.**
   ```bash
   python src/export_web_model.py
   ```
   This writes `static/model/models.json` and `static/model/state.json`, which the site loads.

5. **Commit and push** `static/model/`. GitHub Pages redeploys the site automatically (see [Hosting](#hosting)).

Champion icons are already committed in `static/icons/`. When a new champion appears in the data, run `python src/fetch_champion_icons.py` to fetch the missing icons.

## Using the UI

1. Choose the blue team, the red team and which side has first pick, then click **Start Draft**.
2. Click champions in the grid (grouped by role) in the order they're banned or picked. The team whose turn it is gets a gold outline, and the slot being filled is highlighted.
3. Each team's box shows its bans and picks so far and its top six predictions for its own next action. Those champions are also outlined in gold in the grid.
4. To find a champion quickly, type in **Find champion** to filter the grid. Spaces and punctuation are ignored, so `kogmaw` finds Kog'Maw. Press Enter to choose when only one champion is left, or Esc to clear.
5. Use **Undo** to fix a misclick, or **New draft** to start over.

The layout fits in half a screen and grows with the window. Champion names appear on the icons once the window is big enough to read them; until then, hover over an icon to see its name.

You don't need to enter the role of a pick. The tool assumes the champion plays whichever open role it has been played in most in LCK.

Each draft lives in your own browser tab, so any number of people can use the site at once without affecting each other. Refreshing the page clears the draft.

### Fearless draft (series)

In fearless draft, every champion picked in an earlier game of a series can't be picked or banned again by either team for the rest of the series. Bans don't carry over.

- The **Fearless** bar has a game counter (**−** Game N **+**). Game N allows at most (N − 1) × 10 locked champions: 10 for game 2, up to 40 for game 5.
- When a draft is complete, click **Next game**. That game's 10 picks are saved to the bar, the counter goes up by one, and you go back to setup for the next game. Teams often switch sides, so check the sides before starting. After game 5 there is no next game.
- Locked champions have a red slash in the grid. They can't be clicked, and they're left out of the predictions.
- **Joining partway through a series** (e.g. from game 3): set the counter to the current game with **+**, click **Edit**, then click the champions picked in the games you missed. They fill those games 10 at a time (G1, then G2). Once the limit for the current game is reached, no more can be locked. Clicking a locked champion unlocks it, which also fixes mistakes. Click **Done** when finished.
- The counter can't go below the games already saved or the number of champions already locked; unlock some first.
- The series is saved in your browser, so refreshing the page keeps it. When a new match starts, click **Clear series** on the setup screen.

The models were trained without knowing which champions were fearless-locked in each historical game, so they don't otherwise account for fearless when they predict. The site simply removes locked champions from the list of possible picks and bans.

## Project layout

```
src/
  inspect_data.py          Step 1: print a raw CSV's columns and a sample game
  build_action_dataset.py  Step 2: raw CSVs -> one row per draft action (20 per game)
  baseline_model.py        Step 3: frequency baselines (flat and recency-weighted)
  pick_ban_model.py        Step 4: the real model, with feature code and a backtest
  train_final_models.py    Step 5: train on all games and save models and state
  fetch_champion_icons.py  Step 6a: download champion icons from Riot Data Dragon
  export_web_model.py      Step 7: export models and state as JSON for the website
static/                    The website (what GitHub Pages serves)
  index.html, style.css
  app.js                   UI: draft board, champion grid, prediction panels
  predictor.js             Draft engine: turn order, features, model scoring
  model/                   Exported models.json and state.json (committed)
  icons/                   Champion icons
.github/workflows/         GitHub Pages deploy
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

Oracle's Elixir records each team's own `ban1`–`ban5` and `pick1`–`pick5` along with a `firstPick` flag. `build_action_dataset.py` combines the two to recover the actual order of all 20 actions. The website uses the same schedule (`DRAFT_SCHEDULE` in `predictor.js`) to work out whose turn it is.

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

### Backtesting vs. the live site

- **Backtesting:** `baseline_model.py` and `pick_ban_model.py` train on the oldest 80% of games and score the newest 20%. They report top-1, top-3 and top-5 accuracy. Run them to check whether a change helps:
  ```bash
  python src/baseline_model.py
  python src/pick_ban_model.py
  ```
- **Live site:** `train_final_models.py` trains on every game. It also saves a snapshot of the current stats with each team's latest roster. `export_web_model.py` then converts both to JSON for the website.
- **Data gets stale.** The snapshot is decayed forward from the last game in the data to the day you train, so old data counts for less. **Retrain after adding new data.**

### Predictions in the browser

The trained models are LightGBM decision trees. `export_web_model.py` writes each tree's splits and leaf values to JSON. `predictor.js` then scores a candidate the same way LightGBM does: it walks each tree to a leaf, adds up the leaf values and applies a sigmoid.

`predictor.js` repeats some of the Python code, so if you change either side, change the other to match:

- the feature calculations (`candidate_features` and `role_fit` in `pick_ban_model.py`)
- the draft order (`DRAFT_SCHEDULE` in `build_action_dataset.py`)

When the browser version was written, its predictions were checked against the original Python server over 12 real LCK drafts. The rankings were identical and the scores matched to within floating-point rounding.

## Hosting

The site is deployed to GitHub Pages by [`.github/workflows/pages.yml`](.github/workflows/pages.yml). Every push to `main` publishes the `static/` folder. There's no build step, because the exported model is committed.

One-time setup: in the GitHub repo, go to **Settings → Pages** and set **Source** to **GitHub Actions**. The site will then be at `https://<username>.github.io/<repo-name>/`.

## Data and credits

- Match data: [Oracle's Elixir](https://oracleselixir.com/) by Tim Sevenhuysen.
- Champion icons: Riot Games [Data Dragon](https://developer.riotgames.com/docs/lol#data-dragon).

This project isn't endorsed by Riot Games and doesn't reflect the views of Riot Games or anyone officially involved in producing or managing League of Legends.
