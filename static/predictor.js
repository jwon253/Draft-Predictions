// Browser draft engine: tracks the draft, works out whose turn it is and
// predicts each side's next pick or ban. (Replaces the old src/serve.py.)
//
// Scores candidates with the same four LightGBM models (exported to
// model/models.json by src/export_web_model.py) and the same "as of
// training day" feature state (model/state.json). Feature logic mirrors
// candidate_features / role_fit in src/pick_ban_model.py, and the turn order
// mirrors DRAFT_SCHEDULE in src/build_action_dataset.py: if either of those
// changes, change it here too, then re-export.
//
// The draft lives in this object, one per browser tab, so every visitor
// gets their own draft.

(function (root) {
  "use strict";

  // [order, phase, leader_or_other, action_type, team_slot]
  const DRAFT_SCHEDULE = [
    [1, "ban1", "leader", "ban", 1],
    [2, "ban1", "other", "ban", 1],
    [3, "ban1", "leader", "ban", 2],
    [4, "ban1", "other", "ban", 2],
    [5, "ban1", "leader", "ban", 3],
    [6, "ban1", "other", "ban", 3],
    [7, "pick1", "leader", "pick", 1],
    [8, "pick1", "other", "pick", 1],
    [9, "pick1", "other", "pick", 2],
    [10, "pick1", "leader", "pick", 2],
    [11, "pick1", "leader", "pick", 3],
    [12, "pick1", "other", "pick", 3],
    [13, "ban2", "other", "ban", 4],
    [14, "ban2", "leader", "ban", 4],
    [15, "ban2", "other", "ban", 5],
    [16, "ban2", "leader", "ban", 5],
    [17, "pick2", "other", "pick", 4],
    [18, "pick2", "leader", "pick", 4],
    [19, "pick2", "leader", "pick", 5],
    [20, "pick2", "other", "pick", 5],
  ];

  const K_ZERO_THRESHOLD = 1e-35; // LightGBM's kZeroThreshold

  function otherSide(side) {
    return side === "Blue" ? "Red" : "Blue";
  }

  function lookup(nested, a, b) {
    const inner = nested[a];
    return (inner && inner[b]) || 0;
  }

  // ---- LightGBM tree scoring -------------------------------------------

  function treeOutput(tree, x) {
    if (tree.feature.length === 0) return tree.leaf[0];
    let node = 0;
    while (node >= 0) {
      const decision = tree.decision[node];
      const missingType = (decision >> 2) & 3; // 0 none, 1 zero, 2 NaN
      let fval = x[tree.feature[node]];
      if (missingType !== 2 && Number.isNaN(fval)) fval = 0;
      const isMissing =
        (missingType === 1 && Math.abs(fval) <= K_ZERO_THRESHOLD) ||
        (missingType === 2 && Number.isNaN(fval));
      const goLeft = isMissing ? (decision & 2) !== 0 : fval <= tree.threshold[node];
      node = goLeft ? tree.left[node] : tree.right[node];
    }
    return tree.leaf[~node];
  }

  function predictProba(model, x) {
    let raw = 0;
    for (const tree of model.trees) raw += treeOutput(tree, x);
    return 1 / (1 + Math.exp(-model.sigmoid * raw));
  }

  // ---- Features (mirror of src/pick_ban_model.py) -------------------------

  function roleFit(champRole, roles, candidate, openRoles) {
    if (openRoles.size === 0) return 1.0;
    let total = 0;
    for (const r of roles) total += lookup(champRole, candidate, r);
    if (total === 0) return openRoles.size / roles.length;
    let open = 0;
    for (const r of openRoles) open += lookup(champRole, candidate, r);
    return open / total;
  }

  function maxRosterPick(playerPick, roster, candidate) {
    let best = 0;
    for (const p of roster) best = Math.max(best, lookup(playerPick, p, candidate));
    return best;
  }

  function candidateFeatures(S, candidate, teamname, opponent, ownRoster, oppRoster, ownOpen, oppOpen) {
    return {
      global_pick_w: S.global_pick[candidate] || 0,
      global_ban_w: S.global_ban[candidate] || 0,
      own_pick_w: lookup(S.team_pick, teamname, candidate),
      own_ban_w: lookup(S.team_ban, teamname, candidate),
      opp_pick_w: lookup(S.team_pick, opponent, candidate),
      opp_ban_w: lookup(S.team_ban, opponent, candidate),
      own_roster_pick_w: maxRosterPick(S.player_pick, ownRoster, candidate),
      opp_roster_pick_w: maxRosterPick(S.player_pick, oppRoster, candidate),
      own_role_fit: roleFit(S.champ_role, S.roles, candidate, ownOpen),
      opp_role_fit: roleFit(S.champ_role, S.roles, candidate, oppOpen),
    };
  }

  // ---- Draft engine ---------------------------------------------------------

  class DraftPredictor {
    constructor(models, state) {
      this.models = models;
      this.S = state;
      this.session = { blue_team: null, red_team: null, first_pick: null, actions: [] };
      // Fearless draft: champions picked in earlier games of the series.
      // Nobody can pick or ban them, so they're never predicted either.
      this.locked = new Set();

      // One display role per champion: whichever role it's been played in
      // most in our LCK data (first role wins a tie, like Python's max).
      this.championRole = {};
      for (const c of state.champion_universe) {
        let best = state.roles[0];
        let bestW = -Infinity;
        for (const r of state.roles) {
          const w = lookup(state.champ_role, c, r);
          if (w > bestW) { best = r; bestW = w; }
        }
        this.championRole[c] = best;
      }
    }

    get teams() { return this.S.teams; }
    get roles() { return this.S.roles; }

    sideOf(role) {
      return role === "leader" ? this.session.first_pick : otherSide(this.session.first_pick);
    }

    teamOf(side) {
      return side === "Blue" ? this.session.blue_team : this.session.red_team;
    }

    inferRole(champion, openRoles) {
      let best = null;
      let bestW = -Infinity;
      for (const r of this.S.roles) {
        if (!openRoles.has(r)) continue;
        const w = lookup(this.S.champ_role, champion, r);
        if (w > bestW) { best = r; bestW = w; }
      }
      return best;
    }

    nextActionForSide(side) {
      const completed = new Set(this.session.actions.map(a => a.order));
      for (const [order, phase, role, action_type, team_slot] of DRAFT_SCHEDULE) {
        if (this.sideOf(role) === side && !completed.has(order)) {
          return { order, phase, team_role: role, action_type, team_slot, side };
        }
      }
      return null;
    }

    draftContext() {
      const used = new Set(this.session.actions.map(a => a.champion));
      const filled = { Blue: new Set(), Red: new Set() };
      for (const a of this.session.actions) {
        if (a.action_type === "pick") filled[a.side].add(a.position);
      }
      return { used, filled };
    }

    predictFor(side, topN = 6) {
      const action = this.nextActionForSide(side);
      if (!action) return null;

      const S = this.S;
      const { used, filled } = this.draftContext();
      const oppSide = otherSide(side);
      const teamname = this.teamOf(side);
      const opponent = this.teamOf(oppSide);
      const ownOpen = new Set(S.roles.filter(r => !filled[side].has(r)));
      const oppOpen = new Set(S.roles.filter(r => !filled[oppSide].has(r)));
      const ownRoster = S.rosters[teamname] || [];
      const oppRoster = S.rosters[opponent] || [];
      const model = this.models.phases[action.phase];
      const cols = this.models.feature_cols;

      const scored = [];
      for (const c of S.champion_universe) {
        if (used.has(c) || this.locked.has(c)) continue;
        const feats = candidateFeatures(S, c, teamname, opponent, ownRoster, oppRoster, ownOpen, oppOpen);
        feats.order = action.order;
        feats.team_slot = action.team_slot;
        feats.side_blue = side === "Blue" ? 1 : 0;
        feats.team_leader = action.team_role === "leader" ? 1 : 0;
        scored.push({ champion: c, score: predictProba(model, cols.map(k => feats[k])) });
      }
      scored.sort((a, b) => b.score - a.score); // stable, like Python's sorted
      return { action_type: action.action_type, phase: action.phase, top: scored.slice(0, topN) };
    }

    getState() {
      const S = this.S;
      if (this.session.first_pick === null) {
        return {
          blue_team: null, red_team: null, first_pick: null,
          actions: [], next_order: null, on_the_clock: null,
          used_champions: [], locked_champions: [...this.locked].sort(),
          champion_universe: S.champion_universe,
          predictions: { Blue: null, Red: null },
        };
      }

      const nDone = this.session.actions.length;
      let onTheClock = null;
      if (nDone < 20) {
        const [, phase, role, action_type, team_slot] = DRAFT_SCHEDULE[nDone];
        onTheClock = { side: this.sideOf(role), phase, action_type, team_slot };
      }

      return {
        blue_team: this.session.blue_team, red_team: this.session.red_team,
        first_pick: this.session.first_pick,
        actions: this.session.actions.slice(),
        next_order: nDone < 20 ? nDone + 1 : null,
        on_the_clock: onTheClock,
        used_champions: [...new Set(this.session.actions.map(a => a.champion))].sort(),
        locked_champions: [...this.locked].sort(),
        champion_universe: S.champion_universe,
        predictions: { Blue: this.predictFor("Blue"), Red: this.predictFor("Red") },
      };
    }

    start(blueTeam, redTeam, firstPick) {
      if (firstPick !== "Blue" && firstPick !== "Red") {
        throw new Error("first_pick must be 'Blue' or 'Red'");
      }
      this.session = { blue_team: blueTeam, red_team: redTeam, first_pick: firstPick, actions: [] };
      return this.getState();
    }

    act(champion) {
      if (this.session.first_pick === null) throw new Error("Draft hasn't been started yet");
      if (this.session.actions.length >= 20) throw new Error("Draft is already complete");

      const { used, filled } = this.draftContext();
      if (!this.S.champion_universe.includes(champion)) throw new Error(`Unknown champion: ${champion}`);
      if (used.has(champion)) throw new Error(`${champion} is already picked or banned`);
      if (this.locked.has(champion)) throw new Error(`${champion} was picked earlier in the series (fearless)`);

      const [order, phase, role, action_type, team_slot] = DRAFT_SCHEDULE[this.session.actions.length];
      const side = this.sideOf(role);
      const action = {
        order, phase, action_type, side, teamname: this.teamOf(side), team_slot,
        champion, position: null,
      };
      if (action_type === "pick") {
        const openRoles = new Set(this.S.roles.filter(r => !filled[side].has(r)));
        action.position = this.inferRole(champion, openRoles);
      }
      this.session.actions.push(action);
      return this.getState();
    }

    // Replace the fearless-locked set. Champions already used in the current
    // game are left out, so a lock can never contradict the draft so far.
    setLocked(champions) {
      const used = this.draftContext().used;
      this.locked = new Set(champions.filter(c => this.S.champion_universe.includes(c) && !used.has(c)));
      return this.getState();
    }

    undo() {
      this.session.actions.pop();
      return this.getState();
    }
  }

  async function loadDraftPredictor(baseUrl = "model/") {
    const fetchJson = async name => {
      const res = await fetch(baseUrl + name);
      if (!res.ok) throw new Error(`Couldn't load ${name} (${res.status})`);
      return res.json();
    };
    const [models, state] = await Promise.all([fetchJson("models.json"), fetchJson("state.json")]);
    return new DraftPredictor(models, state);
  }

  const api = { DraftPredictor, loadDraftPredictor, DRAFT_SCHEDULE };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else Object.assign(root, api);
})(typeof window !== "undefined" ? window : globalThis);
