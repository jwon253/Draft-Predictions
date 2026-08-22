"""
Step 6a: pull champion icons from Riot's Data Dragon CDN, once, into a local
folder the overlay serves as static files. This is a one-time asset fetch
(re-run when a new champion releases), not a live dependency -- once
downloaded, the overlay itself never needs the network.

Data Dragon's champion "id" (used in icon URLs) isn't always the display
name (e.g. Wukong's id is "MonkeyKing", Cho'Gath's is "Chogath") -- so this
matches by the "name" field against our own champion_universe rather than
guessing ids, and reports anything it can't match instead of silently
skipping it.

Usage:
    python src/fetch_champion_icons.py
Writes static/icons/<champion>.png for every champion in our data.
"""

import json
import urllib.request
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/processed/lck_draft_actions.parquet")
ICONS_DIR = Path("static/icons")
DDRAGON = "https://ddragon.leagueoflegends.com"


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url) as resp:
        return json.load(resp)


def main() -> None:
    version = fetch_json(f"{DDRAGON}/api/versions.json")[0]
    print(f"Data Dragon version: {version}")

    champion_data = fetch_json(f"{DDRAGON}/cdn/{version}/data/en_US/champion.json")["data"]
    name_to_id = {info["name"]: champ_id for champ_id, info in champion_data.items()}

    actions = pd.read_parquet(DATA_PATH)
    champion_universe = sorted(actions["champion"].unique())

    ICONS_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    downloaded = 0
    for champion in champion_universe:
        champ_id = name_to_id.get(champion)
        if champ_id is None:
            missing.append(champion)
            continue
        dest = ICONS_DIR / f"{champion}.png"
        if dest.exists():
            continue
        url = f"{DDRAGON}/cdn/{version}/img/champion/{champ_id}.png"
        urllib.request.urlretrieve(url, dest)
        downloaded += 1

    print(f"Downloaded {downloaded} new icons ({len(champion_universe) - len(missing) - downloaded} already cached)")
    if missing:
        print(f"Could not match {len(missing)} champion(s) by name: {missing}")


if __name__ == "__main__":
    main()
