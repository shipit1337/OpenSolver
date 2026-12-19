// Simplify view: protocol profiles (one side's simplification settings), flop-texture rule sets in priority
// order (drag to reorder), and flop database runs. Talks to /api/simplify/* (viewer/simplify_api.py), which
// keeps the same files tools/simplify_batch.py reads.

import { get, post, toast, fail } from "./api.js";
import { el } from "./cards.js";

const $ = (id) => document.getElementById(id);
const RANKS = "AKQJT98765432".split("");
const STREETS = ["flop", "turn", "river"];
const SIDES = ["IP", "OOP"];

let st = null;          // last /api/simplify/state
let db = null;          // the database being edited
let prof = null;        // the profile being edited
let profOldName = null;
let visible = false;
let timer = null;
let planRows = null;

/* ------------------------------------------------------------------ texture conditions */

// Every condition a chip can hold: key in the rule JSON, label, and the values offered.
const CONDS = [
  { key: "suits", label: "Suitedness", values: [["rainbow", "Rainbow"], ["two_tone", "Two-tone"], ["monotone", "Monotone"]], multi: true },
  { key: "paired", label: "Pairs", values: [[false, "Unpaired"], [true, "Paired"]] },
  { key: "trips", label: "Trips", values: [[true, "Trips"], [false, "No trips"]] },
  { key: "broadways", label: "Broadways", values: [[0, "No broadway"], [1, "Single broadway"], [2, "Double broadway"], [3, "Triple broadway"]], multi: true },
  { key: "broadways_min", label: "Broadways at least", values: [[1, "1"], [2, "2"], [3, "3"]] },
  { key: "high", label: "High card", values: RANKS.map((r) => [r, r + " high"]), multi: true },
  { key: "high_max", label: "High card or lower", values: RANKS.map((r) => [r, r + " or lower"]) },
  { key: "high_min", label: "High card or higher", values: RANKS.map((r) => [r, r + " or higher"]) },
  { key: "low_max", label: "Low board", values: ["T", "9", "8", "7"].map((r) => [r, "all " + r + " or lower"]) },
  { key: "has", label: "Has card", values: RANKS.map((r) => [r, "a" + ("A8".includes(r) ? "n " : " ") + r]), multi: true },
  { key: "connected", label: "Connected", values: [[true, "Straight possible"], [false, "No straight"]] },
  { key: "gutters", label: "Straights possible", values: [[0, "0"], [1, "1"], [2, "2"], [3, "3"]], multi: true },
];
const condOf = (k) => CONDS.find((c) => c.key === k);

function valueLabel(c, v) {
  const vs = Array.isArray(v) ? v : [v];
  return vs.map((x) => (c.values.find(([val]) => val === x) || [x, String(x)])[1]).join(" / ");
}

// A rule's "when": one object (AND) or a list of objects (OR). The editor always works on a list.
const groupsOf = (when) => (Array.isArray(when) ? when : when && Object.keys(when).length ? [when] : [{}]);
const whenOf = (groups) => (groups.length === 1 ? groups[0] : groups);

function chip(c, v, onEdit, onRemove) {
  const b = el("span", "sp-chip");
  b.appendChild(el("span", "muted", c.label + ": "));
  b.appendChild(el("b", "", valueLabel(c, v)));
  b.title = "Click to change";
  b.onclick = onEdit;
  const x = el("button", "sp-x", "×");
  x.title = "Remove";
  x.onclick = (ev) => { ev.stopPropagation(); onRemove(); };
  b.appendChild(x);
  return b;
}

/** A small picker under `anchor`: choose a condition, then its value(s). Calls done(key, value). */
function pickCondition(anchor, done, start) {
  document.querySelectorAll(".sp-pop").forEach((p) => p.remove());
  const pop = el("div", "sp-pop");
  // clicks inside stay inside: choosing a category replaces the menu's items, and the outside-click check
  // below would see the clicked item gone from the page and close the menu
  pop.addEventListener("click", (ev) => ev.stopPropagation());
  const close = () => pop.remove();
  const showValues = (c, cur) => {
    pop.replaceChildren(el("div", "sp-pop-head", c.label));
    const sel = new Set((Array.isArray(cur) ? cur : cur === undefined ? [] : [cur]).map(String));
    const wrap = el("div", "sp-pop-vals");
    for (const [val, lab] of c.values) {
      const o = el("button", "btn tiny" + (sel.has(String(val)) ? " primary" : ""), lab);
      o.onclick = () => {
        if (!c.multi) { done(c.key, val); close(); return; }
        if (sel.has(String(val))) sel.delete(String(val)); else sel.add(String(val));
        o.classList.toggle("primary");
      };
      wrap.appendChild(o);
    }
    pop.appendChild(wrap);
    if (c.multi) {
      pop.appendChild(el("p", "hint", "Pick one or more (more than one means any of them)."));
      const ok = el("button", "btn small primary", "Done");
      ok.onclick = () => {
        const vals = c.values.map(([v]) => v).filter((v) => sel.has(String(v)));
        if (vals.length) done(c.key, vals.length === 1 ? vals[0] : vals);
        close();
      };
      pop.appendChild(ok);
    }
  };
  if (start) showValues(condOf(start.key), start.value);
  else {
    pop.appendChild(el("div", "sp-pop-head", "Add condition"));
    for (const c of CONDS) {
      const o = el("button", "sp-pop-item", c.label);
      o.onclick = () => showValues(c);
      pop.appendChild(o);
    }
  }
  const r = anchor.getBoundingClientRect();
  pop.style.left = Math.min(r.left, innerWidth - 300) + "px";
  pop.style.top = r.bottom + 4 + "px";
  document.body.appendChild(pop);
  setTimeout(() => document.addEventListener("click", function off(ev) {
    if (!pop.contains(ev.target)) { close(); document.removeEventListener("click", off); }
  }), 0);
}

/* ------------------------------------------------------------------ drag to reorder */

function draggable(li, list, index, rerender) {
  // only the handle starts a drag: a draggable row would keep its inputs and menus from taking clicks
  li.draggable = false;
  li.addEventListener("mousedown", (ev) => { li.draggable = !!ev.target.closest(".sp-handle"); });
  li.ondragstart = (ev) => {
    ev.stopPropagation();
    ev.dataTransfer.setData("text/plain", String(index));
    li.classList.add("dragging");
  };
  li.ondragend = () => { li.classList.remove("dragging"); li.draggable = false; };
  li.ondragover = (ev) => { ev.preventDefault(); li.classList.add("drop"); };
  li.ondragleave = () => li.classList.remove("drop");
  li.ondrop = (ev) => {
    ev.preventDefault();
    li.classList.remove("drop");
    const from = Number(ev.dataTransfer.getData("text/plain"));
    if (Number.isNaN(from) || from === index) return;
    const [m] = list.splice(from, 1);
    list.splice(index, 0, m);
    rerender();
  };
}

/* ------------------------------------------------------------------ texture rule sets */

function profileSelect(value, allowNext, onChange) {
  const s = el("select", "sp-prof-sel");
  const names = ["full", ...st.profiles.map((p) => p.name)];
  if (allowNext) s.appendChild(new Option("(next rule decides)", ""));
  for (const n of names) s.appendChild(new Option(n === "full" ? "Full (no simplification)" : n, n));
  if (value && !names.includes(value)) s.appendChild(new Option(value + " (missing)", value));
  s.value = value || "";
  s.onchange = () => onChange(s.value);
  return s;
}

function renderRules() {
  const ol = $("sp-rules");
  ol.replaceChildren();
  db.textures.forEach((rule, i) => {
    const li = el("li", "sp-rule");
    draggable(li, db.textures, i, renderRules);
    li.appendChild(el("span", "sp-handle", "⋮⋮"));
    li.appendChild(el("span", "sp-num", String(i + 1)));
    const body = el("div", "sp-rule-body");
    const groups = groupsOf(rule.when);
    groups.forEach((g, gi) => {
      if (gi) body.appendChild(el("div", "sp-or", "or"));
      const row = el("div", "sp-group");
      const keys = Object.keys(g);
      if (!keys.length) row.appendChild(el("span", "sp-chip any", "Any flop"));
      for (const k of keys) {
        const c = condOf(k);
        if (!c) { row.appendChild(el("span", "sp-chip", `${k}: ${JSON.stringify(g[k])}`)); continue; }
        row.appendChild(chip(c, g[k],
          (ev) => pickCondition(ev.currentTarget, (key, v) => { g[key] = v; rule.when = whenOf(groups); renderRules(); }, { key: k, value: g[k] }),
          () => { delete g[k]; rule.when = whenOf(groups); renderRules(); }));
      }
      const add = el("button", "btn tiny ghost", "+ and");
      add.title = "Add a condition that must also hold";
      add.onclick = (ev) => pickCondition(ev.currentTarget, (key, v) => { g[key] = v; rule.when = whenOf(groups); renderRules(); });
      row.appendChild(add);
      if (groups.length > 1) {
        const rm = el("button", "btn tiny ghost", "remove row");
        rm.onclick = () => { groups.splice(gi, 1); rule.when = whenOf(groups); renderRules(); };
        row.appendChild(rm);
      }
      body.appendChild(row);
    });
    const orBtn = el("button", "btn tiny ghost", "+ or");
    orBtn.title = "Add an alternative row: the rule matches if any row matches";
    orBtn.onclick = () => { groups.push({}); rule.when = whenOf(groups); renderRules(); };
    body.appendChild(orBtn);
    li.appendChild(body);
    li.appendChild(el("span", "sp-arrow", "→"));
    const picks = el("div", "sp-side-picks");
    rule.profiles = rule.profiles || {};
    for (const side of db.sides) {
      const lab = el("label", "sp-side");
      lab.appendChild(el("span", "muted", side));
      lab.appendChild(profileSelect(rule.profiles[side], true, (v) => {
        if (v) rule.profiles[side] = v; else delete rule.profiles[side];
      }));
      picks.appendChild(lab);
    }
    li.appendChild(picks);
    const del = el("button", "sp-x big", "×");
    del.title = "Delete this rule set";
    del.onclick = () => { db.textures.splice(i, 1); renderRules(); };
    li.appendChild(del);
    ol.appendChild(li);
  });
  const dp = $("sp-default-profiles");
  dp.replaceChildren();
  db.default_profiles = db.default_profiles || {};
  for (const side of db.sides) {
    const lab = el("label", "sp-side");
    lab.appendChild(el("span", "muted", side));
    lab.appendChild(profileSelect(db.default_profiles[side] || "full", false, (v) => { db.default_profiles[side] = v; }));
    dp.appendChild(lab);
  }
}

/* ------------------------------------------------------------------ database form */

function fillDbForm() {
  $("sp-spot").value = db.spot || "";
  const fs = $("sp-flops");
  fs.replaceChildren();
  for (const f of st.flop_files) fs.appendChild(new Option(f.split(/[\\/]/).pop(), f));
  if (db.flops && typeof db.flops === "string" && !st.flop_files.includes(db.flops)) fs.appendChild(new Option(db.flops, db.flops));
  fs.value = typeof db.flops === "string" ? db.flops : (st.flop_files.find((f) => f.endsWith("wsolver_81.txt")) || "");
  for (const s of SIDES) $("sp-side-" + s).checked = db.sides.includes(s);
  $("sp-full").checked = db.full !== false;
  const se = db.settings || {};
  $("sp-sacc").value = se.search_accuracy ?? 1.0;
  $("sp-acc").value = se.accuracy ?? 0.3;
  $("sp-threads").value = se.threads ?? 0;
  $("sp-alg").value = se.algorithm || "";
  $("sp-after").value = (se.after_build || []).join("\n");
  $("sp-out").value = db.out || "results";
  const save = se.save === false ? "" : (se.save === true ? "no_rivers" : se.save ?? "no_rivers");
  document.querySelectorAll("input[name=sp-save]").forEach((r) => { r.checked = r.value === save; });
  $("sp-ws").textContent = `Workspace: ${st.workspace}`;
}

function readDbForm() {
  db.spot = $("sp-spot").value.trim();
  db.flops = $("sp-flops").value;
  db.sides = SIDES.filter((s) => $("sp-side-" + s).checked);
  db.full = $("sp-full").checked;
  db.out = $("sp-out").value.trim() || "results";
  const save = document.querySelector("input[name=sp-save]:checked").value;
  db.settings = Object.assign(db.settings || {}, {
    search_accuracy: Number($("sp-sacc").value) || 1.0,
    accuracy: Number($("sp-acc").value) || 0.3,
    threads: Number($("sp-threads").value) || 0,
    algorithm: $("sp-alg").value.trim(),
    info_freq: "auto",
    after_build: $("sp-after").value.split("\n").map((x) => x.trim()).filter(Boolean),
    save: save || false,
  });
}

async function saveDb() {
  readDbForm();
  await post("/api/simplify/database", { database: db });
  st.tree_sizes = (await get("/api/simplify/state")).tree_sizes;   // the spot file may have changed
  renderProfile();
  toast("Saved");
}

/* ------------------------------------------------------------------ profile editor */

const RULE_KINDS = [
  ["", "Any card"], ["board_pairs", "Board pairs"], ["flush_completes", "Flush completes"],
  ["straight_completes", "Straight completes"], ["broadway_straight_completes", "Broadway straight completes"],
  ["connector_straight_completes", "Suited-connector straight completes"], ["overcard", "Overcard"], ["card", "Card is"],
];
const LINES = [["", "Any line"], ["aggressor", "I was the aggressor"], ["caller", "I called (donk spot)"], ["checked", "Checked through (probe)"]];
const BETS = [["", "Any"], ["1", "Bet called"], ["2", "Raised"], ["3", "3-bet"], ["4", "4-bet"]];

function sel(options, value, onChange, cls = "") {
  const s = el("select", cls);
  for (const [v, l] of options) s.appendChild(new Option(l, v));
  s.value = value == null ? "" : String(value);
  s.onchange = () => onChange(s.value);
  return s;
}
function input(value, onChange, ph = "", cls = "") {
  const i = el("input", cls);
  i.value = value ?? "";
  i.placeholder = ph;
  i.spellcheck = false;
  i.oninput = () => onChange(i.value);
  return i;
}
const parseSizes = (t) => t.split(/[,\s]+/).map((x) => x.trim()).filter(Boolean);

/** The tree's sizes on a street ("bet" or "raise"), from the database's spot file. */
const treeSizes = (street, kind) => ((st && st.tree_sizes && st.tree_sizes[street]) || {})[kind] || [];
const sizeLabel = (v) => v === "x" ? "check" : v === "a" ? "all-in" : v + "%";

/** A menu of the tree's sizes (plus check when `check`), keeping a value that isn't in the tree, and an
 * "other..." entry that asks for any size. */
function sizePick(street, kind, value, onChange, check = false, none = "") {
  const opts = treeSizes(street, kind).slice();
  if (check) opts.push("x");
  if (value && !opts.includes(String(value))) opts.push(String(value));
  const s = el("select", "sp-size");
  if (none) s.appendChild(new Option(none, ""));
  else if (!opts.length) s.appendChild(new Option("(no tree sizes)", ""));
  for (const v of opts) s.appendChild(new Option(sizeLabel(v), v));
  s.appendChild(new Option("other...", "__other"));
  s.value = value == null || value === "" ? (none ? "" : opts[0] || "") : String(value);
  if (s.value !== String(value ?? "") && s.value) onChange(s.value);   // a new rule takes the first tree size
  s.onchange = () => {
    if (s.value !== "__other") { onChange(s.value); return; }
    const v = (prompt("Size in % of pot (a = all-in, x = check)", "") || "").trim().toLowerCase();
    if (v) onChange(v);
    renderProfile();
  };
  return s;
}

/** Toggle chips for choosing several of the tree's sizes; `values` is edited in place. */
function sizeChips(street, kind, values, onChange) {
  const box = el("span", "sp-size-chips");
  const tree = treeSizes(street, kind);
  const all = tree.slice();
  // No list saved means every tree size: show them all picked, and save nothing while that stays true.
  if (!values.length) values = tree.slice();
  const save = onChange;
  onChange = (v) => save(v.length === tree.length && tree.every((x) => v.includes(x)) ? [] : v);
  for (const v of values) if (!all.includes(v)) all.push(v);
  if (!all.length) box.appendChild(el("span", "muted", "no sizes in the tree on this street"));
  for (const v of all) {
    const b = el("button", "sp-szchip" + (values.includes(v) ? " on" : ""), sizeLabel(v));
    b.type = "button";
    b.onclick = () => {
      const next = values.includes(v) ? values.filter((x) => x !== v) : values.concat([v]);
      onChange(all.filter((x) => next.includes(x)));
      renderProfile();
    };
    box.appendChild(b);
  }
  const add = el("button", "sp-szchip add", "+");
  add.type = "button";
  add.title = "A size that isn't in the tree";
  add.onclick = () => {
    const v = (prompt("Size in % of pot (a = all-in)", "") || "").trim().toLowerCase();
    if (v && !values.includes(v)) onChange(values.concat([v]));
    renderProfile();
  };
  box.appendChild(add);
  return box;
}

function renderRuleList(street, pd) {
  const ol = el("ol", "sp-prules");
  pd.rules = pd.rules || [];
  const rerender = () => renderProfile();
  pd.rules.forEach((r, i) => {
    const li = el("li", "sp-prule");
    draggable(li, pd.rules, i, rerender);
    li.appendChild(el("span", "sp-handle", "⋮⋮"));
    li.appendChild(el("span", "sp-num", String(i + 1)));
    if (street !== "flop") {
      li.appendChild(sel(LINES, r.line, (v) => { if (v) r.line = v; else delete r.line; }, "sp-small"));
      li.appendChild(sel(BETS, r.bets, (v) => { if (v) r.bets = Number(v); else delete r.bets; }, "sp-small"));
      li.appendChild(sel(RULE_KINDS, r.when, (v) => { if (v) r.when = v; else delete r.when; renderProfile(); }, "sp-small"));
      if (r.when === "card") li.appendChild(input(r.ranks, (v) => { r.ranks = v.toUpperCase(); }, "ranks e.g. 7 or AK", "sp-ranks"));
      const notL = el("label", "sp-not");
      const nb = el("input");
      nb.type = "checkbox";
      nb.checked = !!r.not;
      nb.onchange = () => { if (nb.checked) r.not = true; else delete r.not; };
      notL.append(nb, " not");
      li.appendChild(notL);
    }
    li.appendChild(el("span", "sp-arrow", "→"));
    li.appendChild(sizePick(street, "bet", r.size, (v) => { r.size = v; }, true));
    const del = el("button", "sp-x", "×");
    del.onclick = () => { pd.rules.splice(i, 1); renderProfile(); };
    li.appendChild(del);
    ol.appendChild(li);
  });
  return ol;
}

function renderStreet(street) {
  prof.streets = prof.streets || {};
  const s = prof.streets[street] || { mode: "full" };
  const box = el("div", "sp-street");
  const head = el("div", "sp-street-head");
  head.appendChild(el("b", "", street[0].toUpperCase() + street.slice(1)));
  head.appendChild(sel([["full", "Full tree"], ["auto", "Best size (EV)"], ["schemes", "Best scheme (EV)"], ["protocol", "Protocol"]],
    s.mode || "full", (v) => {
      if (v === "full") delete prof.streets[street];
      else prof.streets[street] = Object.assign({ mode: v }, v === "protocol" ? { profile_data: { default: "100", rules: [] } } : {});
      renderProfile();
    }));
  box.appendChild(head);
  if (s.mode === "auto") {
    box.appendChild(el("span", "hint", "Sizes to choose one from, per spot"));
    box.appendChild(sizeChips(street, "bet", s.sizes || [], (v) => { if (v.length) s.sizes = v; else delete s.sizes; }));
  } else if (s.mode === "schemes") {
    box.appendChild(el("span", "hint", "Schemes of one or two sizes; the best per spot is used"));
    s.schemes = s.schemes || [];
    const ol = el("ol", "sp-prules");
    s.schemes.forEach((sc, i) => {
      const parts = parseSizes(sc);
      const li = el("li", "sp-prule");
      li.appendChild(el("span", "sp-num", String(i + 1)));
      const set = (a, b) => { s.schemes[i] = [a, b].filter(Boolean).join(" "); };
      li.appendChild(sizePick(street, "bet", parts[0], (v) => set(v, parseSizes(s.schemes[i])[1])));
      li.appendChild(el("span", "muted", "+"));
      li.appendChild(sizePick(street, "bet", parts[1] || "", (v) => set(parseSizes(s.schemes[i])[0], v), false, "(one size)"));
      const del = el("button", "sp-x", "×");
      del.onclick = () => { s.schemes.splice(i, 1); renderProfile(); };
      li.appendChild(del);
      ol.appendChild(li);
    });
    box.appendChild(ol);
    const add = el("button", "btn tiny", "+ scheme");
    add.onclick = () => { s.schemes.push(treeSizes(street, "bet")[0] || "50"); renderProfile(); };
    box.appendChild(add);
  } else if (s.mode === "protocol") {
    const pd = s.profile_data = s.profile_data || { default: "100", rules: [] };
    box.appendChild(el("span", "hint", street === "flop" ? "The flop size" :
      "Rules in priority order (drag); the first that matches the new card and line sets the size. x = check (no bet)."));
    if (street !== "flop") box.appendChild(renderRuleList(street, pd));
    const row = el("div", "sp-prule-tools");
    if (street !== "flop") {
      const add = el("button", "btn tiny", "+ rule");
      add.onclick = () => { pd.rules.push({ size: treeSizes(street, "bet")[0] || "50" }); renderProfile(); };
      row.appendChild(add);
    }
    row.appendChild(el("span", "muted", street === "flop" ? "Size" : "Everything else →"));
    row.appendChild(sizePick(street, "bet", pd.default, (v) => { pd.default = v; }, street !== "flop"));
    const fl = el("label", "sp-not");
    const fb = el("input");
    fb.type = "checkbox";
    fb.checked = !!s.force_bet;
    fb.onchange = () => { if (fb.checked) s.force_bet = true; else delete s.force_bet; };
    fl.append(fb, " range bet (never check)");
    row.appendChild(fl);
    box.appendChild(row);
  }
  if (s.mode && s.mode !== "full") {
    const rr = el("div", "sp-prule-tools");
    rr.appendChild(el("span", "muted", "Raises:"));
    const rs = s.raises || {};
    rr.appendChild(sel([["", "one size, best by EV"], ["full", "keep all sizes"]], rs.mode === "full" ? "full" : "", (v) => {
      if (v === "full") s.raises = { mode: "full" }; else delete s.raises;
      renderProfile();
    }, "sp-small"));
    if (rs.mode !== "full") {
      rr.appendChild(el("span", "muted", "from"));
      rr.appendChild(sizeChips(street, "raise", rs.sizes || [], (z) => { if (z.length) s.raises = { sizes: z }; else delete s.raises; }));
    }
    box.appendChild(rr);
  }
  return box;
}

function renderProfile() {
  const box = $("sp-prof-edit");
  box.replaceChildren();
  if (!prof) { box.appendChild(el("p", "muted", "No profile yet: press New.")); return; }
  const nm = el("label", "field");
  nm.appendChild(el("span", "", "Name"));
  nm.appendChild(input(prof.name, (v) => { prof.name = v; }, "BTN SRP standard"));
  box.appendChild(nm);
  const err = st && st.tree_sizes && st.tree_sizes.error;
  if (err) box.appendChild(el("p", "sp-warn", "The size menus are empty: " + err +
    " Pick your spot file under Database > Spot file and the menus fill with the tree's sizes."));
  for (const s of STREETS) box.appendChild(renderStreet(s));
}

/** Refill the profile list; load `selectName` (or, with none loaded yet, the first profile) into the editor. */
function fillProfilePicker(selectName) {
  const p = $("sp-prof-pick");
  p.replaceChildren();
  for (const x of st.profiles) p.appendChild(new Option(x.name, x.name));
  const want = selectName || (prof ? null : st.profiles[0] && st.profiles[0].name);
  const found = want && st.profiles.find((x) => x.name === want);
  if (found) {
    prof = JSON.parse(JSON.stringify(found));
    delete prof._file;
    profOldName = found.name;
  }
  p.value = profOldName || "";
  renderProfile();
}

/* ------------------------------------------------------------------ run + results */

function renderTable() {
  const t = $("sp-table");
  t.replaceChildren();
  const sum = st.summary || [];
  if (sum.length) {
    const cols = Object.keys(sum[0]);
    const hr = el("tr");
    for (const c of cols) hr.appendChild(el("th", "", c));
    t.appendChild(el("thead")).appendChild(hr);
    const tb = el("tbody");
    for (const r of sum) {
      const tr = el("tr");
      for (const c of cols) tr.appendChild(el("td", /EV|cost|seconds|weight/.test(c) ? "num" : "", r[c] ?? ""));
      tb.appendChild(tr);
    }
    t.appendChild(tb);
  } else if (planRows) {
    const hr = el("tr");
    for (const c of ["Flop", "Texture", ...db.sides]) hr.appendChild(el("th", "", c));
    t.appendChild(el("thead")).appendChild(hr);
    const tb = el("tbody");
    for (const r of planRows) {
      const tr = el("tr");
      tr.appendChild(el("td", "", r.flop));
      const tx = r.texture;
      tr.appendChild(el("td", "muted", `${tx.suits.replace("_", "-")}${tx.paired ? ", paired" : ""}, ${tx.high}-high` +
        `${tx.broadways ? `, ${tx.broadways} broadway` : ""}${tx.connected ? ", connected" : ""}`));
      for (const s of db.sides) {
        const n = r.profiles[s];
        tr.appendChild(el("td", r.missing.includes(n) ? "err" : "", n === "full" ? "Full" : n));
      }
      tb.appendChild(tr);
    }
    t.appendChild(tb);
  }
}

function renderRun() {
  $("sp-state").textContent = st.running ? "running" : st.last_rc ? `stopped (${st.last_rc})` : "idle";
  $("sp-state").className = "tag" + (st.running ? " busy" : "");
  $("sp-run").classList.toggle("hidden", st.running);
  $("sp-stop").classList.toggle("hidden", !st.running);
  $("sp-log").textContent = (st.log || []).join("\n");
  renderTable();
}

async function refresh(full = false) {
  st = await get("/api/simplify/state");
  if (full || !db) {
    db = st.database;
    db.textures = db.textures || [];
    db.sides = db.sides || ["IP", "OOP"];
    fillDbForm();
    fillSpotPicker().catch(() => {});
    renderRules();
    fillProfilePicker();
  }
  renderRun();
}

export function showSimplify(on) {
  visible = on;
  clearInterval(timer);
  if (on) {
    refresh(!db).catch(fail);
    timer = setInterval(() => { if (visible) refresh().catch(() => {}); }, 3000);
  }
}

/** Fill the Spot file menu with spot files the server found near the package and benchmark folders. */
async function fillSpotPicker() {
  const s = $("sp-spot-pick");
  const files = (await post("/api/simplify/spots", {})).files || [];
  s.replaceChildren(new Option(files.length ? "Spot files found on this PC..." : "No spot files found nearby: type the path above", ""));
  for (const f of files) s.appendChild(new Option(f, f));
}

/** Save the database after the spot file changed, then reload the tree's sizes into the profile editor. */
async function spotChanged() {
  try { await saveDb(); } catch (e) { fail(e); }
}

export function initSimplify() {
  $("sp-spot-pick").onchange = () => {
    const v = $("sp-spot-pick").value;
    if (!v) return;
    $("sp-spot").value = v;
    $("sp-spot-pick").value = "";
    spotChanged();
  };
  $("sp-spot").onchange = () => spotChanged();
  $("sp-add-rule").onclick = () => { db.textures.push({ when: {}, profiles: {} }); renderRules(); };
  $("sp-save-db").onclick = () => saveDb().catch(fail);
  for (const s of SIDES) $("sp-side-" + s).onchange = () => { readDbForm(); renderRules(); };
  $("sp-plan").onclick = async () => {
    try {
      await saveDb();
      planRows = (await post("/api/simplify/plan", {})).flops;
      st.summary = [];
      renderTable();
    } catch (e) { fail(e); }
  };
  $("sp-run").onclick = async () => {
    try {
      await saveDb();
      await post("/api/simplify/run", { only: $("sp-only").value.trim() });
      toast("Database run started");
      await refresh();
    } catch (e) { fail(e); }
  };
  $("sp-stop").onclick = () => post("/api/simplify/stop", {}).then(() => refresh()).catch(fail);
  $("sp-prof-pick").onchange = () => fillProfilePicker($("sp-prof-pick").value);
  $("sp-prof-new").onclick = () => {
    prof = { name: "New profile", streets: {} };
    profOldName = null;
    renderProfile();
  };
  $("sp-prof-dup").onclick = () => {
    if (!prof) return;
    prof = JSON.parse(JSON.stringify(prof));
    prof.name += " copy";
    profOldName = null;
    renderProfile();
  };
  $("sp-prof-save").onclick = async () => {
    try {
      await post("/api/simplify/profile", { profile: prof, old_name: profOldName });
      profOldName = prof.name;
      toast("Profile saved");
      st = await get("/api/simplify/state");
      fillProfilePicker(prof.name);
      renderRules();
    } catch (e) { fail(e); }
  };
  $("sp-prof-del").onclick = async () => {
    if (!profOldName) { prof = null; renderProfile(); return; }
    try {
      await post("/api/simplify/profile_delete", { name: profOldName });
      prof = null;
      profOldName = null;
      st = await get("/api/simplify/state");
      fillProfilePicker();
      renderRules();
    } catch (e) { fail(e); }
  };
}
