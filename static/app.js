const setupEl = document.getElementById("setup");
const draftEl = document.getElementById("draft");
const blueTeamSel = document.getElementById("blueTeam");
const redTeamSel = document.getElementById("redTeam");
const firstPickSel = document.getElementById("firstPick");

const dataInfoEl = document.getElementById("dataInfo");
const startBtn = document.getElementById("startBtn");
const nextGameBtn = document.getElementById("nextGameBtn");

// All prediction work happens in the browser (predictor.js) -- there's no
// server, so each visitor's draft lives only in their own tab.
let predictor = null;
let lastState = null;

const ROLE_LABELS = { top: "Top", jng: "Jng", mid: "Mid", bot: "Bot", sup: "Sup" };
let ROLE_ORDER = [];
let CHAMPION_ROLE = {};
// Grid row overrides for champions whose most-played LCK role (what the grid
// uses by default) is out of date with the current meta. Display only: the
// models still use each champion's real role history.
const ROLE_OVERRIDES = {
  "Camille": "top",
  "Sett": "top",
  "Tryndamere": "top",
  "Diana": "jng",
  "Nidalee": "jng",
  "Rek'Sai": "jng",
  "Zilean": "sup",
  "Zyra": "sup",
};

const iconUrl = champion => `icons/${encodeURIComponent(champion)}.png`;

// ---- Fearless series -------------------------------------------------------
// In fearless draft, every champion picked in an earlier game of the series
// is unavailable to both teams for the rest of it (bans don't carry over).
// Finished games are saved with "Next game"; champions from games watched
// elsewhere can be locked by hand with "Edit". Kept in localStorage so a
// refresh between games doesn't lose the series.

const SERIES_KEY = "lckDraftPredictor.series.v1";
const MAX_GAME = 5; // best of 5
const PER_GAME = 10; // each finished game locks its 10 picks
let series = loadSeries();
let editingLocks = false;
let seriesNotice = ""; // one-off message shown in the bar, e.g. "limit reached"

// series = {
//   gameNumber: which game of the series is being drafted now (1-5),
//   games:  finished games saved with "Next game", each with its number,
//   manual: champions locked by hand, standing in for games not watched
// }
function loadSeries() {
  try {
    const saved = JSON.parse(localStorage.getItem(SERIES_KEY));
    if (saved && Array.isArray(saved.games) && Array.isArray(saved.manual)) {
      saved.games.forEach((g, i) => { if (!g.number) g.number = i + 1; });
      if (!saved.gameNumber) {
        saved.gameNumber = Math.min(MAX_GAME,
          saved.games.length + Math.ceil(saved.manual.length / PER_GAME) + 1);
      }
      return saved;
    }
  } catch (e) { /* missing or unreadable: start fresh */ }
  return { gameNumber: 1, games: [], manual: [] };
}

function saveSeries() {
  try { localStorage.setItem(SERIES_KEY, JSON.stringify(series)); } catch (e) { /* storage blocked */ }
}

function lockedChampions() {
  const all = new Set(series.manual);
  for (const g of series.games) for (const c of [...g.picks.Blue, ...g.picks.Red]) all.add(c);
  return [...all];
}

// Game N comes after N-1 finished games, so at most (N-1) x 10 champions.
const lockLimit = () => (series.gameNumber - 1) * PER_GAME;

// The counter can't go below the games already saved, or below what the
// champions already locked need (unlock some first).
const minGameNumber = () => Math.max(
  series.games.length + 1,
  Math.ceil(lockedChampions().length / PER_GAME) + 1,
);

function setGameNumber(n) {
  series.gameNumber = Math.min(MAX_GAME, Math.max(minGameNumber(), n));
  seriesNotice = "";
  saveSeries();
  render(lastState);
}

function toggleLock(champion) {
  seriesNotice = "";
  if (lockedChampions().includes(champion)) {
    series.manual = series.manual.filter(c => c !== champion);
    for (const g of series.games) {
      g.picks.Blue = g.picks.Blue.filter(c => c !== champion);
      g.picks.Red = g.picks.Red.filter(c => c !== champion);
    }
  } else if (lockedChampions().length >= lockLimit()) {
    seriesNotice = series.gameNumber === 1
      ? "Game 1 has no earlier games. Use + to set which game this is."
      : `Game ${series.gameNumber} allows ${lockLimit()} locked. Unlock one first, or use + if this is a later game.`;
    render(lastState);
    return;
  } else {
    series.manual.push(champion);
  }
  saveSeries();
  render(predictor.setLocked(lockedChampions()));
}

function renderSetupSeries() {
  const infoEl = document.getElementById("seriesInfo");
  const locked = lockedChampions().length;
  infoEl.classList.toggle("hidden", locked === 0 && series.games.length === 0 && series.gameNumber === 1);
  const last = series.games[series.games.length - 1];
  document.getElementById("seriesInfoText").textContent =
    `Fearless series: game ${series.gameNumber} next, ${locked} champions locked` +
    (last ? ` (last game: ${last.blue_team} vs ${last.red_team}).` : ".");
}

// Styled replacement for window.confirm (which the browser draws in its own
// look). Resolves true when the user confirms; Esc or Cancel resolve false.
const confirmEl = document.getElementById("confirmDialog");
function confirmDialog({ title, message, okLabel = "Clear", champions = [] }) {
  document.getElementById("confirmTitle").textContent = title;
  document.getElementById("confirmMessage").textContent = message;
  document.getElementById("confirmOk").textContent = okLabel;
  const champsEl = document.getElementById("confirmChamps");
  champsEl.innerHTML = champions.map(c => `<img src="${iconUrl(c)}" alt="${c}" title="${c}">`).join("");
  champsEl.classList.toggle("hidden", champions.length === 0);
  confirmEl.returnValue = "cancel";
  confirmEl.showModal();
  document.getElementById("confirmCancel").focus();
  return new Promise(resolve => {
    confirmEl.addEventListener("close", () => resolve(confirmEl.returnValue === "ok"), { once: true });
  });
}
// clicking the dimmed backdrop cancels
confirmEl.addEventListener("click", e => { if (e.target === confirmEl) confirmEl.close("cancel"); });

document.getElementById("clearSeriesBtn").addEventListener("click", async () => {
  if (!await confirmDialog({
    title: "Clear the fearless series?",
    message: "All locked champions become available again and the series goes back to game 1.",
    okLabel: "Clear series",
    champions: lockedChampions(),
  })) return;
  series = { gameNumber: 1, games: [], manual: [] };
  saveSeries();
  renderSetupSeries();
});

nextGameBtn.addEventListener("click", () => {
  const picks = { Blue: [], Red: [] };
  for (const a of [...lastState.actions].sort((x, y) => x.team_slot - y.team_slot)) {
    if (a.action_type === "pick") picks[a.side].push(a.champion);
  }
  series.games.push({ number: series.gameNumber, blue_team: lastState.blue_team, red_team: lastState.red_team, picks });
  series.gameNumber = Math.min(MAX_GAME, series.gameNumber + 1);
  seriesNotice = "";
  saveSeries();
  showSetup();
});

// Each earlier game is drawn like a team board: blue's picks in a row of 5
// above red's. layoutSeries() puts four games per row and tells the CSS how
// much height the bar takes, so the grid shrinks just enough to fit.
let seriesBlocks = 0;

function renderSeries(state) {
  const el = document.getElementById("series");
  const icon = c => `<img src="${iconUrl(c)}" alt="${c}" title="${c}">`;
  const block = (label, title, rows) => `
    <div class="series-game" title="${title}">
      <span class="series-label">${label}</span>
      <div class="series-rows">${rows.map(([cls, champs]) =>
        `<div class="series-picks ${cls}">${champs.map(icon).join("")}</div>`).join("")}</div>
    </div>`;

  // Each block knows how to remove itself, for "Clear G#" on the latest one.
  const blocks = series.games.map(g => ({
    number: g.number,
    champions: [...g.picks.Blue, ...g.picks.Red],
    clear: () => { series.games = series.games.filter(x => x !== g); },
    html: block(`G${g.number}`, `Game ${g.number}: ${g.blue_team} (Blue) vs ${g.red_team} (Red)`,
                [["Blue", g.picks.Blue], ["Red", g.picks.Red]]),
  }));
  // Hand-locked champions fill the games that weren't saved, 10 per game:
  // starting from game 3, the first 10 are game 1 and the next 10 game 2.
  const savedNumbers = new Set(series.games.map(g => g.number));
  const unsaved = [];
  for (let n = 1; n < MAX_GAME; n++) if (!savedNumbers.has(n)) unsaved.push(n);
  for (let k = 0; k < series.manual.length; k += PER_GAME) {
    const chunk = series.manual.slice(k, k + PER_GAME);
    const number = unsaved[k / PER_GAME];
    blocks.push({
      number: number || MAX_GAME,
      champions: chunk,
      clear: () => { series.manual = series.manual.filter(c => !chunk.includes(c)); },
      html: block(number ? `G${number}` : "+", `${number ? `Game ${number}: ` : ""}locked by hand`,
                  [["", chunk.slice(0, 5)], ["", chunk.slice(5)]].filter(([, champs]) => champs.length)),
    });
  }
  blocks.sort((x, y) => x.number - y.number);
  const latest = blocks[blocks.length - 1];

  const lockedCount = lockedChampions().length;
  const limit = lockLimit();
  const hint = seriesNotice ||
    (editingLocks
      ? (limit ? `Click champions in the grid to lock or unlock them (${limit - lockedCount} left).`
               : "Use + to set which game this is, then click champions to lock them.")
      : (blocks.length ? "" : "Picks from finished games get locked here."));

  el.classList.toggle("editing", editingLocks);
  el.innerHTML = `
    <div class="series-header">
      <span class="series-title">Fearless${editingLocks ? '<span class="editing-tag">Editing locks</span>' : ""}</span>
      <span class="game-stepper">
        <button id="gameDownBtn" class="small" title="Earlier game"
          ${series.gameNumber <= minGameNumber() ? "disabled" : ""}>−</button>
        <span class="series-game-number">Game ${series.gameNumber}</span>
        <button id="gameUpBtn" class="small" title="Later game"
          ${series.gameNumber >= MAX_GAME ? "disabled" : ""}>+</button>
      </span>
      <span class="series-count ${lockedCount >= limit && limit ? "full" : ""}">${lockedCount}/${limit} locked</span>
      <span class="series-hint ${seriesNotice ? "notice" : ""}" title="${hint}">${hint}</span>
      <span class="series-actions">
      ${latest ? `<button id="clearLatestBtn" class="small danger" title="Unlock the champions from game ${latest.number}">Clear G${latest.number}</button>` : ""}
      ${latest || series.gameNumber > 1 ? `<button id="clearAllBtn" class="small danger" title="Unlock every champion and go back to game 1">Clear all</button>` : ""}
      <button id="editLocksBtn" class="small">${editingLocks ? "Done" : "Edit"}</button>
      </span>
    </div>
    ${blocks.length ? `<div class="series-games">${blocks.map(b => b.html).join("")}</div>` : ""}`;
  document.getElementById("editLocksBtn").addEventListener("click", () => {
    editingLocks = !editingLocks;
    seriesNotice = "";
    render(lastState);
  });
  // The game counter stays put, so the cleared game's 10 can be re-locked
  // by hand; use − afterwards if that game shouldn't count any more.
  if (latest) document.getElementById("clearLatestBtn").addEventListener("click", async () => {
    if (!await confirmDialog({
      title: `Clear game ${latest.number}?`,
      message: `These champions from game ${latest.number} become available again.`,
      okLabel: `Clear G${latest.number}`,
      champions: latest.champions,
    })) return;
    latest.clear();
    seriesNotice = "";
    saveSeries();
    render(predictor.setLocked(lockedChampions()));
  });
  // Full reset, same as "Clear series" on the setup screen.
  const clearAllBtn = document.getElementById("clearAllBtn");
  if (clearAllBtn) clearAllBtn.addEventListener("click", async () => {
    if (!await confirmDialog({
      title: "Clear all fearless locks?",
      message: "Every locked champion becomes available again and the counter goes back to game 1.",
      okLabel: "Clear all",
      champions: lockedChampions(),
    })) return;
    series = { gameNumber: 1, games: [], manual: [] };
    seriesNotice = "";
    saveSeries();
    render(predictor.setLocked([]));
  });
  document.getElementById("gameDownBtn").addEventListener("click", () => setGameNumber(series.gameNumber - 1));
  document.getElementById("gameUpBtn").addEventListener("click", () => setGameNumber(series.gameNumber + 1));

  seriesBlocks = blocks.length;
}

// All four earlier games of a best of 5 sit on one row (two icon rows), with
// the fearless icons shrinking to fit the width (see --ficon in style.css).
// Tell the CSS how much height the bar takes so the grid can fit around it:
// fearless icons are about 0.85 of a grid icon in wide windows, so each
// icon row counts as 0.85 of a grid row (a slight overestimate when narrow).
// On phones (see the mobile section of style.css) two games per row instead,
// so the icons can be bigger.
const phoneQuery = window.matchMedia("(max-width: 520px)");
const gamesPerRow = () => (phoneQuery.matches ? 2 : 4);

function layoutSeries() {
  const perRow = gamesPerRow();
  const gamesEl = document.querySelector(".series-games");
  if (gamesEl) {
    gamesEl.style.gridTemplateColumns = `repeat(${perRow}, max-content)`;
    gamesEl.style.setProperty("--games-per-row", perRow);
  }
  const blockRows = Math.ceil(seriesBlocks / perRow);
  draftEl.style.setProperty("--series-rows", 2 * 0.85 * blockRows);
  draftEl.style.setProperty("--series-extra", `${36 + 4 * blockRows}px`);
}
window.addEventListener("resize", () => { if (lastState) layoutSeries(); });

// ---- Team pickers -------------------------------------------------------------
// A native <select> can't show images, so each team <select> gets a custom
// dropdown on top (the hidden <select> stays the source of truth). Every team
// shows a badge in its color with its short name; dropping a logo into
// static/teams/<team name>.webp makes it show that logo instead.

const TEAM_BADGES = {
  "BNK FEARX": ["BFX", "#f2a900"],
  "DN SOOPers": ["DNS", "#1f4fa3"],
  "Dplus Kia": ["DK", "#0fa3a3"],
  "Gen.G": ["GEN", "#a8862f"],
  "HANJIN BRION": ["BRO", "#1d6b3a"],
  "Hanwha Life Esports": ["HLE", "#f37321"],
  "KT Rolster": ["KT", "#d7141a"],
  "Kiwoom DRX": ["DRX", "#3d6fd6"],
  "Nongshim RedForce": ["NS", "#c8102e"],
  "T1": ["T1", "#e2012d"],
};

// Teams whose logo file turned out to be missing, so it's only asked for once.
const missingLogos = new Set();
// ...and ones already loaded, so redraws show the logo at once (no badge flash).
const loadedLogos = new Set();
function logoLoaded(img) {
  loadedLogos.add(img.dataset.team);
  img.parentNode.classList.add("has-logo");
}
function logoFailed(img) {
  missingLogos.add(img.dataset.team);
  img.remove();
}

function teamBadge(team) {
  const [abbr, color] = TEAM_BADGES[team] ||
    [team.split(/\s+/).map(w => w[0]).join("").slice(0, 3).toUpperCase(), "#666"];
  const img = missingLogos.has(team) ? "" :
    `<img src="teams/${encodeURIComponent(team)}.webp" alt="" data-team="${team}"
      onload="logoLoaded(this)" onerror="logoFailed(this)">`;
  return `<span class="team-logo${loadedLogos.has(team) ? " has-logo" : ""}" style="--team-color:${color}"><span class="team-abbr">${abbr}</span>${img}</span>`;
}

function makeTeamPicker(sel) {
  sel.classList.add("native-hidden");
  sel.tabIndex = -1;
  const old = sel.parentNode.querySelector(".team-picker");
  if (old) old.remove();

  const picker = document.createElement("div");
  picker.className = "team-picker";
  picker.innerHTML = `
    <button type="button" class="team-picker-btn" aria-haspopup="listbox" aria-expanded="false"></button>
    <ul class="team-picker-list hidden" role="listbox" tabindex="-1">${
      [...sel.options].map((o, i) =>
        `<li role="option" data-index="${i}">${teamBadge(o.value)}<span class="team-picker-name">${o.textContent}</span></li>`
      ).join("")}</ul>`;
  sel.after(picker);

  const btn = picker.querySelector(".team-picker-btn");
  const list = picker.querySelector(".team-picker-list");
  const items = [...list.children];
  let active = sel.selectedIndex;

  const sync = () => {
    const o = sel.options[sel.selectedIndex];
    btn.innerHTML = `${teamBadge(o.value)}<span class="team-picker-name">${o.textContent}</span><span class="team-picker-caret">▾</span>`;
    items.forEach((li, i) => li.setAttribute("aria-selected", i === sel.selectedIndex));
  };
  const highlight = i => {
    active = (i + items.length) % items.length;
    items.forEach((li, j) => li.classList.toggle("active", j === active));
    items[active].scrollIntoView({ block: "nearest" });
  };
  const open = () => {
    list.classList.remove("hidden");
    btn.setAttribute("aria-expanded", "true");
    highlight(sel.selectedIndex);
  };
  const close = () => {
    list.classList.add("hidden");
    btn.setAttribute("aria-expanded", "false");
  };
  const choose = i => {
    sel.selectedIndex = i;
    sel.dispatchEvent(new Event("change"));
    sync();
    close();
    btn.focus();
  };
  const isOpen = () => !list.classList.contains("hidden");

  btn.addEventListener("click", () => (isOpen() ? close() : open()));
  btn.addEventListener("keydown", e => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!isOpen()) open();
      else highlight(active + (e.key === "ArrowDown" ? 1 : -1));
    } else if ((e.key === "Enter" || e.key === " ") && isOpen()) {
      e.preventDefault();
      choose(active);
    } else if (e.key === "Escape" || e.key === "Tab") {
      close();
    }
  });
  items.forEach((li, i) => {
    li.addEventListener("mousemove", () => { if (i !== active) highlight(i); });
    li.addEventListener("click", () => choose(i));
  });
  document.addEventListener("click", e => { if (!picker.contains(e.target)) close(); });
  sync();
}

// ---- Setup and draft controls ---------------------------------------------

// Blur every champion icon (for screenshots or demos). Remembered between visits.
const ICONS_KEY = "lckDraftPredictor.iconsHidden";
const iconsBtn = document.getElementById("iconsBtn");
function setIconsHidden(hidden) {
  document.body.classList.toggle("icons-hidden", hidden);
  iconsBtn.setAttribute("aria-pressed", hidden);
  iconsBtn.title = hidden ? "Show champion icons" : "Blur champion icons (e.g. for screenshots)";
  iconsBtn.setAttribute("aria-label", iconsBtn.title);
  try { localStorage.setItem(ICONS_KEY, hidden ? "1" : ""); } catch (e) { /* storage blocked */ }
}
iconsBtn.addEventListener("click", () => setIconsHidden(!document.body.classList.contains("icons-hidden")));
try { setIconsHidden(localStorage.getItem(ICONS_KEY) === "1"); } catch (e) { /* storage blocked */ }

async function init() {
  startBtn.disabled = true;
  dataInfoEl.textContent = "Loading model…";
  try {
    predictor = await loadDraftPredictor("model/");
  } catch (e) {
    dataInfoEl.textContent = `Couldn't load the model: ${e.message}`;
    return;
  }

  const teams = predictor.teams;
  for (const sel of [blueTeamSel, redTeamSel]) {
    sel.innerHTML = teams.map(t => `<option value="${t}">${t}</option>`).join("");
  }
  if (teams.length > 1) redTeamSel.selectedIndex = 1;
  for (const sel of [blueTeamSel, redTeamSel]) makeTeamPicker(sel);

  ROLE_ORDER = predictor.roles;
  CHAMPION_ROLE = { ...predictor.championRole, ...ROLE_OVERRIDES };

  const { last_game_date, as_of } = predictor.S;
  // Link the source of the past games (every pick and ban), so people can
  // look at the drafts the predictions learned from.
  dataInfoEl.innerHTML = `Trained on LCK games up to ${last_game_date} (model built ${as_of}). ` +
    `Past pro games, with every pick and ban, come from ` +
    `<a href="https://oracleselixir.com/tools/downloads" target="_blank" rel="noopener">Oracle's Elixir match data ↗</a>.`;
  renderSetupSeries();
  startBtn.disabled = false;
}

function showSetup() {
  editingLocks = false;
  draftEl.classList.add("hidden");
  setupEl.classList.remove("hidden");
  renderSetupSeries();
}

startBtn.addEventListener("click", () => {
  predictor.start(blueTeamSel.value, redTeamSel.value, firstPickSel.value);
  const state = predictor.setLocked(lockedChampions());
  setupEl.classList.add("hidden");
  draftEl.classList.remove("hidden");
  render(state);
});

document.getElementById("undoBtn").addEventListener("click", () => {
  render(predictor.undo());
});

document.getElementById("newDraftBtn").addEventListener("click", showSetup);

function pickChampion(champion) {
  clearSearch();
  if (editingLocks) {
    toggleLock(champion);
    return;
  }
  try {
    render(predictor.act(champion));
  } catch (e) {
    alert(e.message);
  }
}

// ---- Champion search ------------------------------------------------------
// Icons are too small for name labels when the window is narrow, so typing
// filters the grid instead. Matching ignores case, spaces and punctuation
// ("kogmaw" finds Kog'Maw), and Enter picks when exactly one champion is left.

const searchEl = document.getElementById("search");
const normalize = s => s.toLowerCase().replace(/[^a-z0-9]/g, "");

function searchMatches() {
  const q = normalize(searchEl.value);
  if (!q) return null;
  return [...document.querySelectorAll(".champ-btn")].filter(b => normalize(b.dataset.champion).includes(q));
}

function applySearch() {
  const matches = searchMatches();
  const matchSet = new Set(matches || []);
  for (const btn of document.querySelectorAll(".champ-btn")) {
    btn.classList.toggle("dim", matches !== null && !matchSet.has(btn));
    btn.classList.toggle("match", matches !== null && matchSet.has(btn) && !btn.disabled);
  }
}

function clearSearch() {
  searchEl.value = "";
  applySearch();
}

searchEl.addEventListener("input", applySearch);
searchEl.addEventListener("keydown", e => {
  if (e.key === "Escape") {
    clearSearch();
  } else if (e.key === "Enter") {
    const available = (searchMatches() || []).filter(b => !b.disabled);
    if (available.length === 1) pickChampion(available[0].dataset.champion);
  }
});

// ---- Rendering --------------------------------------------------------------

function slotHtml(side, type, slotNum, champion, onClock) {
  const isActive = !!onClock && onClock.side === side && onClock.action_type === type && onClock.team_slot === slotNum;
  const cls = `slot ${type}` + (champion ? " filled" : " empty") + (isActive ? " active" : "");
  const label = (type === "ban" ? "B" : "P") + slotNum;
  const inner = champion
    ? `<img src="${iconUrl(champion)}" alt="${champion}" title="${label}: ${champion}"><span class="slot-label">${label}</span>`
    : `<span class="slot-label">${label}</span>`;
  return `<div class="${cls}">${inner}${isActive ? '<div class="slot-arrow">▼</div>' : ""}</div>`;
}

// One box per team: name and next action, its bans and picks so far, then
// its top 6 predictions for its own next action.
function renderTeam(el, side, state) {
  const teamName = side === "Blue" ? state.blue_team : state.red_team;
  const prediction = state.predictions[side];
  el.classList.toggle("on-clock", !!state.on_the_clock && state.on_the_clock.side === side);

  const bySlot = { ban: Array(5).fill(null), pick: Array(5).fill(null) };
  for (const a of state.actions) {
    if (a.side === side) bySlot[a.action_type][a.team_slot - 1] = a.champion;
  }
  const group = type => `<div class="slot-group">${
    bySlot[type].map((c, i) => slotHtml(side, type, i + 1, c, state.on_the_clock)).join("")
  }</div>`;

  const oc = state.on_the_clock;
  const next = oc && oc.side === side
    ? `▶ ${oc.action_type} ${oc.action_type === "ban" ? "B" : "P"}${oc.team_slot}`
    : prediction ? `next: ${prediction.action_type} (${prediction.phase})` : "done";
  const preds = prediction
    ? `<ol class="preds">${prediction.top.map((p, i) =>
        `<li class="pred" title="${p.champion}">
           <span class="rank">${i + 1}</span>
           <img src="${iconUrl(p.champion)}" alt="">
           <span class="pred-name">${p.champion}</span>
           <span class="score">${(p.score * 100).toFixed(1)}%</span>
         </li>`).join("")}</ol>`
    : `<div class="preds-done">No actions left</div>`;

  el.innerHTML = `
    <div class="team-header"><span class="team-name">${teamBadge(teamName)}<span class="team-name-text">${teamName}<span class="team-side"> (${side})</span></span></span><span class="team-next">${next}</span></div>
    <div class="team-body">
      <div class="board">
        <div class="board-heading">Bans</div>${group("ban")}
        <div class="board-heading">Picks</div>${group("pick")}
      </div>
      ${preds}
    </div>`;
}

function render(state) {
  lastState = state;
  renderTeam(document.getElementById("blueTeamBox"), "Blue", state);
  renderTeam(document.getElementById("redTeamBox"), "Red", state);
  renderSeries(state);

  // Status pill and grid frame take the color of the side on the clock.
  const statusEl = document.getElementById("status");
  const turnSide = state.on_the_clock ? state.on_the_clock.side : null;
  if (turnSide) {
    const { action_type, team_slot } = state.on_the_clock;
    const team = turnSide === "Blue" ? state.blue_team : state.red_team;
    const slot = (action_type === "ban" ? "B" : "P") + team_slot;
    statusEl.innerHTML = `<span class="turn-pill">${turnSide} · ${team} to ${action_type.toUpperCase()} ${slot}</span>` +
      `<span class="turn-count">${state.next_order}/20</span>`;
  } else {
    statusEl.innerHTML = `<span class="turn-pill">Draft complete</span>`;
  }
  for (const s of ["Blue", "Red"]) {
    statusEl.classList.toggle(`turn-${s}`, turnSide === s);
    document.getElementById("grid").classList.toggle(`turn-${s}`, turnSide === s);
  }
  document.querySelector(".teams").classList.toggle("live", !!turnSide);
  nextGameBtn.classList.toggle("hidden", !!state.on_the_clock || series.gameNumber >= MAX_GAME);

  const usedSet = new Set(state.used_champions);
  const lockedSet = new Set(state.locked_champions);
  // Each team's top 6 gets outlined in its side's color in the grid.
  const topOf = side => new Set(((state.predictions[side] && state.predictions[side].top) || []).map(p => p.champion));
  const blueTop = topOf("Blue");
  const redTop = topOf("Red");

  const gridEl = document.getElementById("grid");
  gridEl.classList.toggle("editing", editingLocks);
  gridEl.innerHTML = "";
  for (const role of ROLE_ORDER) {
    const champsInRole = state.champion_universe.filter(c => CHAMPION_ROLE[c] === role);

    const band = document.createElement("div");
    band.className = "role-band";
    const roleGrid = document.createElement("div");
    roleGrid.className = "role-grid";

    for (const champ of champsInRole) {
      const used = usedSet.has(champ);
      const locked = lockedSet.has(champ);
      const btn = document.createElement("button");
      btn.className = "champ-btn" + (used ? " used" : "") + (locked ? " locked" : "") +
        (!used && blueTop.has(champ) ? " top-blue" : "") +
        (!used && redTop.has(champ) ? " top-red" : "");
      btn.title = locked ? `${champ} (locked: picked earlier in the series)` : champ;
      btn.dataset.champion = champ;
      btn.innerHTML = `<img src="${iconUrl(champ)}" alt="${champ}"><span class="name">${champ}</span>`;
      // In edit mode, any champion not already in this game can be locked/unlocked.
      btn.disabled = editingLocks ? used : (used || locked || !state.on_the_clock);
      btn.addEventListener("click", () => pickChampion(champ));
      roleGrid.appendChild(btn);
    }

    band.innerHTML = `<div class="role-label">${ROLE_LABELS[role]}</div>`;
    band.appendChild(roleGrid);
    gridEl.appendChild(band);
  }

  const logEl = document.getElementById("log");
  // One tile per action: order, icon, name, then the slot (and role for picks),
  // edged in the side's color; bans are greyed like on the board.
  logEl.innerHTML = state.actions.map(a => {
    const slot = (a.action_type === "ban" ? "B" : "P") + a.team_slot;
    const tag = a.position ? `${slot} · ${a.position}` : slot;
    const title = `${a.order}. ${a.side} ${a.action_type}: ${a.champion}${a.position ? " (" + a.position + ")" : ""}`;
    return `<div class="log-entry ${a.action_type} ${a.side}" title="${title}">
      <span class="log-order">${a.order}</span>
      <img src="${iconUrl(a.champion)}" alt="">
      <span class="log-champ">${a.champion}</span>
      <span class="log-tag">${tag}</span>
    </div>`;
  }).join("");

  layoutSeries();
  applySearch();
}

init();
