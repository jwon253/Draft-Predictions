const setupEl = document.getElementById("setup");
const draftEl = document.getElementById("draft");
const blueTeamSel = document.getElementById("blueTeam");
const redTeamSel = document.getElementById("redTeam");
const firstPickSel = document.getElementById("firstPick");

const dataInfoEl = document.getElementById("dataInfo");
const startBtn = document.getElementById("startBtn");

// All prediction work happens in the browser (predictor.js) -- there's no
// server, so each visitor's draft lives only in their own tab.
let predictor = null;

const ROLE_LABELS = { top: "Top", jng: "Jng", mid: "Mid", bot: "Bot", sup: "Sup" };
let ROLE_ORDER = [];
let CHAMPION_ROLE = {};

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

  ROLE_ORDER = predictor.roles;
  CHAMPION_ROLE = predictor.championRole;

  const { last_game_date, as_of } = predictor.S;
  dataInfoEl.textContent = `Trained on LCK games up to ${last_game_date} (model built ${as_of}).`;
  startBtn.disabled = false;
}

startBtn.addEventListener("click", () => {
  const state = predictor.start(blueTeamSel.value, redTeamSel.value, firstPickSel.value);
  setupEl.classList.add("hidden");
  draftEl.classList.remove("hidden");
  render(state);
});

document.getElementById("undoBtn").addEventListener("click", () => {
  render(predictor.undo());
});

document.getElementById("newDraftBtn").addEventListener("click", () => {
  draftEl.classList.add("hidden");
  setupEl.classList.remove("hidden");
});

function pickChampion(champion) {
  try {
    clearSearch();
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
  return [...document.querySelectorAll(".champ-btn")].filter(b => normalize(b.title).includes(q));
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
    if (available.length === 1) pickChampion(available[0].title);
  }
});

function slotHtml(side, type, slotNum, champion, onClock) {
  const isActive = !!onClock && onClock.side === side && onClock.action_type === type && onClock.team_slot === slotNum;
  const cls = `slot ${type}` + (champion ? " filled" : " empty") + (isActive ? " active" : "");
  const label = (type === "ban" ? "B" : "P") + slotNum;
  const inner = champion
    ? `<img src="icons/${encodeURIComponent(champion)}.png" alt="${champion}" title="${label}: ${champion}"><span class="slot-label">${label}</span>`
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

  const next = prediction ? `next: ${prediction.action_type} (${prediction.phase})` : "done";
  const preds = prediction
    ? `<ol class="preds">${prediction.top.map((p, i) =>
        `<li class="pred" title="${p.champion}">
           <span class="rank">${i + 1}</span>
           <img src="icons/${encodeURIComponent(p.champion)}.png" alt="">
           <span class="pred-name">${p.champion}</span>
           <span class="score">${(p.score * 100).toFixed(1)}%</span>
         </li>`).join("")}</ol>`
    : `<div class="preds-done">No actions left</div>`;

  el.innerHTML = `
    <div class="team-header"><span class="team-name">${teamName} (${side})</span><span class="team-next">${next}</span></div>
    <div class="team-body">
      <div class="board">
        <div class="board-heading">Bans</div>${group("ban")}
        <div class="board-heading">Picks</div>${group("pick")}
      </div>
      ${preds}
    </div>`;
}

function render(state) {
  renderTeam(document.getElementById("blueTeamBox"), "Blue", state);
  renderTeam(document.getElementById("redTeamBox"), "Red", state);

  const statusEl = document.getElementById("status");
  if (state.on_the_clock) {
    const { side, action_type, phase } = state.on_the_clock;
    const team = side === "Blue" ? state.blue_team : state.red_team;
    statusEl.textContent = `${state.next_order}/20 · ${team} to ${action_type}`;
  } else {
    statusEl.textContent = "Draft complete";
  }

  const usedSet = new Set(state.used_champions);
  const topSet = new Set([
    ...((state.predictions.Blue && state.predictions.Blue.top) || []).map(p => p.champion),
    ...((state.predictions.Red && state.predictions.Red.top) || []).map(p => p.champion),
  ]);

  const gridEl = document.getElementById("grid");
  gridEl.innerHTML = "";
  for (const role of ROLE_ORDER) {
    const champsInRole = state.champion_universe.filter(c => CHAMPION_ROLE[c] === role);

    const band = document.createElement("div");
    band.className = "role-band";
    const roleGrid = document.createElement("div");
    roleGrid.className = "role-grid";

    for (const champ of champsInRole) {
      const btn = document.createElement("button");
      btn.className = "champ-btn" + (usedSet.has(champ) ? " used" : "") + (topSet.has(champ) && !usedSet.has(champ) ? " candidate-top" : "");
      btn.title = champ;
      btn.innerHTML = `<img src="icons/${encodeURIComponent(champ)}.png" alt="${champ}"><span class="name">${champ}</span>`;
      btn.disabled = usedSet.has(champ) || !state.on_the_clock;
      btn.addEventListener("click", () => pickChampion(champ));
      roleGrid.appendChild(btn);
    }

    band.innerHTML = `<div class="role-label">${ROLE_LABELS[role]}</div>`;
    band.appendChild(roleGrid);
    gridEl.appendChild(band);
  }

  const logEl = document.getElementById("log");
  logEl.innerHTML = state.actions.map(a =>
    `<div class="log-entry ${a.action_type} ${a.side}">${a.order}. ${a.side} ${a.action_type}: ${a.champion}${a.position ? " (" + a.position + ")" : ""}</div>`
  ).join("");

  applySearch();
}

init();
