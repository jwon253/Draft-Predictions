const setupEl = document.getElementById("setup");
const draftEl = document.getElementById("draft");
const blueTeamSel = document.getElementById("blueTeam");
const redTeamSel = document.getElementById("redTeam");
const firstPickSel = document.getElementById("firstPick");

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || res.statusText);
  }
  return res.json();
}

const ROLE_LABELS = { top: "Top", jng: "Jungle", mid: "Mid", bot: "Bot", sup: "Support" };
let ROLE_ORDER = [];
let CHAMPION_ROLE = {};

async function loadTeams() {
  const { teams } = await api("/api/teams");
  for (const sel of [blueTeamSel, redTeamSel]) {
    sel.innerHTML = teams.map(t => `<option value="${t}">${t}</option>`).join("");
  }
  if (teams.length > 1) redTeamSel.selectedIndex = 1;
}

async function loadChampionRoles() {
  const data = await api("/api/champion_roles");
  ROLE_ORDER = data.roles;
  CHAMPION_ROLE = data.champion_role;
}

document.getElementById("startBtn").addEventListener("click", async () => {
  const state = await api("/api/draft/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      blue_team: blueTeamSel.value,
      red_team: redTeamSel.value,
      first_pick: firstPickSel.value,
    }),
  });
  setupEl.classList.add("hidden");
  draftEl.classList.remove("hidden");
  render(state);
});

document.getElementById("undoBtn").addEventListener("click", async () => {
  render(await api("/api/draft/undo", { method: "POST" }));
});

document.getElementById("newDraftBtn").addEventListener("click", () => {
  draftEl.classList.add("hidden");
  setupEl.classList.remove("hidden");
});

async function pickChampion(champion) {
  try {
    render(await api("/api/draft/act", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ champion }),
    }));
  } catch (e) {
    alert(e.message);
  }
}

function renderPanel(el, side, teamName, prediction, isOnClock) {
  el.classList.toggle("on-clock", !!isOnClock);
  const label = prediction ? `${teamName} — next: ${prediction.action_type} (${prediction.phase})` : `${teamName} — done`;
  const boxes = (prediction ? prediction.top : []).map((p, i) =>
    `<div class="pred-box">
       <span class="rank">${i + 1}.</span>
       <img class="pred-icon" src="/static/icons/${encodeURIComponent(p.champion)}.png" alt="">
       <span class="pred-name">${p.champion}</span>
       <span class="score">${(p.score * 100).toFixed(1)}%</span>
     </div>`
  ).join("");
  el.innerHTML = `<div style="font-size:12px;font-weight:bold;margin-bottom:4px">${label}</div>${boxes}`;
}

function slotEl(side, type, slotNum, champion, onClock) {
  const isActive = !!onClock && onClock.side === side && onClock.action_type === type && onClock.team_slot === slotNum;
  const div = document.createElement("div");
  div.className = "slot" + (champion ? " filled" : " empty") + (isActive ? " active" : "");
  const label = (type === "ban" ? "B" : "P") + slotNum;
  div.innerHTML = champion
    ? `<img src="/static/icons/${encodeURIComponent(champion)}.png" alt="${champion}"><span class="slot-label">${label}</span>`
    : `<span class="slot-label">${label}</span>`;
  if (isActive) {
    const arrow = document.createElement("div");
    arrow.className = "slot-arrow";
    arrow.textContent = "▼";
    div.appendChild(arrow);
  }
  return div;
}

function renderTeamBoard(el, side, state) {
  const bySlot = { ban: Array(5).fill(null), pick: Array(5).fill(null) };
  for (const a of state.actions) {
    if (a.side === side) bySlot[a.action_type][a.team_slot - 1] = a.champion;
  }

  el.innerHTML = "";
  for (const type of ["ban", "pick"]) {
    const heading = document.createElement("div");
    heading.className = "team-board-heading";
    heading.textContent = type === "ban" ? "Bans" : "Picks";
    el.appendChild(heading);

    const row = document.createElement("div");
    row.className = "slot-group";
    for (let i = 1; i <= 5; i++) row.appendChild(slotEl(side, type, i, bySlot[type][i - 1], state.on_the_clock));
    el.appendChild(row);
  }
}

function render(state) {
  const onClockSide = state.on_the_clock && state.on_the_clock.side;
  renderPanel(document.getElementById("bluePanel"), "Blue", state.blue_team, state.predictions.Blue, onClockSide === "Blue");
  renderPanel(document.getElementById("redPanel"), "Red", state.red_team, state.predictions.Red, onClockSide === "Red");

  const statusEl = document.getElementById("status");
  if (state.on_the_clock) {
    const { side, action_type, phase } = state.on_the_clock;
    const team = side === "Blue" ? state.blue_team : state.red_team;
    statusEl.textContent = `Action ${state.next_order}/20 — ${team} (${side}) to ${action_type} (${phase})`;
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
    const columns = Math.ceil(champsInRole.length / 2); // forces exactly 2 rows per role band

    const band = document.createElement("div");
    band.className = "role-band";
    const roleGrid = document.createElement("div");
    roleGrid.className = "role-grid";
    roleGrid.style.gridTemplateColumns = `repeat(${columns}, 48px)`;

    for (const champ of champsInRole) {
      const btn = document.createElement("button");
      btn.className = "champ-btn" + (usedSet.has(champ) ? " used" : "") + (topSet.has(champ) && !usedSet.has(champ) ? " candidate-top" : "");
      btn.title = champ;
      btn.innerHTML = `<img src="/static/icons/${encodeURIComponent(champ)}.png" alt="${champ}"><span class="name">${champ}</span>`;
      btn.disabled = usedSet.has(champ) || !state.on_the_clock;
      btn.addEventListener("click", () => pickChampion(champ));
      roleGrid.appendChild(btn);
    }

    band.innerHTML = `<div class="role-label">${ROLE_LABELS[role]}</div>`;
    band.appendChild(roleGrid);
    gridEl.appendChild(band);
  }

  renderTeamBoard(document.getElementById("blueBoard"), "Blue", state);
  renderTeamBoard(document.getElementById("redBoard"), "Red", state);

  const logEl = document.getElementById("log");
  logEl.innerHTML = state.actions.map(a =>
    `<div class="log-entry ${a.action_type} ${a.side}">${a.order}. ${a.side} ${a.action_type}: ${a.champion}${a.position ? " (" + a.position + ")" : ""}</div>`
  ).join("");
}

loadTeams();
loadChampionRoles();
