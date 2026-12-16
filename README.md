# LCK Draft Predictor

Predicts the next pick or ban in a League of Legends pro draft (LCK).

Enter each ban and pick as it happens. Each team's box shows the 6 champions it's most likely to choose next.

**Live site:** <https://jwon253.github.io/Draft-Predictions/>

Everything runs in the browser, so there's no server. The predictions come from LightGBM models trained on [Oracle's Elixir](https://oracleselixir.com/) match data.

## Run locally

```bash
python -m http.server 8000 -d static
```

Then open <http://localhost:8000/>.

> Opening `index.html` straight from disk won't work. The browser blocks the model files.

## Using it

1. Choose both teams and who picks first, then click **Start Draft**.
2. Click each champion in the order it's banned or picked.
3. Watch each team's top 6 guesses in its box. They're also outlined in the grid in the team's color.

| Control | What it does |
|---|---|
| **Undo** | Takes back the last pick or ban |
| **New draft** | Goes back to team selection |
| **Search box** | Filters the grid (computer only). Enter picks the champion when only one is left |
| **Eye button** | Blurs champion icons, e.g. for screenshots |

New to pro drafts? The setup screen has a short visual guide.

### Fearless draft

In a series, a champion **picked** in an earlier game is locked for both teams. Bans don't carry over.

| Control | What it does |
|---|---|
| **Next game** | Saves the finished draft's picks and starts the next game |
| **− Game N +** | Sets which game of the series this is |
| **Edit** | Lock or unlock champions by hand, e.g. if you joined at game 3 |
| **Clear G#** | Removes the latest game's locks |
| **Clear all** | Resets the series |

The series is saved in your browser, so refreshing keeps it.

## Update the model

Needs Python 3.10+. Put the Oracle's Elixir yearly CSVs in `data/raw/`, then run from the repo root:

```bash
pip install -r requirements.txt

python src/build_action_dataset.py   # raw CSVs -> one row per draft action
python src/train_final_models.py     # train on every game
python src/export_web_model.py       # write static/model/ for the site
python src/fetch_champion_icons.py   # only if a new champion appeared
```

Commit `static/model/` (and any new icons) and push. The site redeploys automatically.

> Retrain whenever you add new data. Older games count for less over time.

## How it works

- **Draft order:** pro drafts follow a fixed order of 20 bans and picks.
- **Four models:** ban phase 1, ban phase 2, pick phase 1 and pick phase 2. Each one scores every available champion.
- **What it looks at:**
  - how often the champion is picked or banned (overall, by each team, and by each roster's players)
  - whether it fits a role the team still needs
  - recent games count more, halving every 45 days
- **In the browser:** the models' decision trees are exported to JSON and scored by `predictor.js`.

### Notes for changes

- **Keep Python and JavaScript in sync.** `predictor.js` repeats the feature code (`pick_ban_model.py`) and the draft order (`DRAFT_SCHEDULE` in `build_action_dataset.py`). Change both, then re-export.
- **Check accuracy.** `python src/pick_ban_model.py` trains on older games and scores newer ones.
- **Move a champion to another role row** in the grid: add it to `ROLE_OVERRIDES` in `static/app.js`.

## Project layout

```
src/            data pipeline, training and export scripts
static/         the website (index.html, app.js, predictor.js, style.css)
  model/        exported models (committed)
  icons/        champion icons
  teams/        team logos
data/, models/  raw data and trained models (not committed)
```

## Hosting

Every push to `main` publishes `static/` to GitHub Pages (`.github/workflows/pages.yml`).

One-time setup: **Settings → Pages → Source: GitHub Actions**.

## Credits

- Match data: [Oracle's Elixir](https://oracleselixir.com/) by Tim Sevenhuysen
- Champion icons: Riot Games [Data Dragon](https://developer.riotgames.com/docs/lol#data-dragon)

Not endorsed by Riot Games. Doesn't reflect the views of Riot Games or anyone officially involved in producing or managing League of Legends.
