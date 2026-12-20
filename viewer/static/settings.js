import { fail, get, post, prefs } from "./api.js";

const fields = ["ahead", "accuracy", "seconds", "frequency_tolerance", "big_blind"];
const input = (key) => document.getElementById("drill-" + key);

export function drillSettings() {
  for (const key of fields) {
    if (!input(key).checkValidity()) {
      location.hash = "#settings";
      requestAnimationFrame(() => input(key).reportValidity());
      throw new Error("Check the highlighted drill setting.");
    }
  }
  return Object.fromEntries(fields.map((key) => [key, Number(input(key).value)]));
}

let savingDevice = false;

export function updateDevice(st) {
  const available = st.devices?.includes("gpu");
  document.getElementById("device-settings").classList.toggle("hidden", !available);
  const field = document.getElementById("solve-device");
  const gpu = field.querySelector('option[value="gpu"]');
  if (gpu) gpu.textContent = st.gpu_name ? `GPU (${st.gpu_name})` : "GPU";
  const hybrid = field.querySelector('option[value="hybrid"]');
  if (hybrid) hybrid.hidden = !st.devices?.includes("hybrid");   // any GPU (#582, #589)
  if (!savingDevice) field.value = st.device;
  field.disabled = savingDevice || st.solving || st.dead || benchRunning;
  const changed = currentDevice !== st.device;
  currentDevice = st.device;
  mainSolving = st.solving || st.dead;
  if (changed && benchShown) renderBench(benchShown);   // its verdict mentions the device set
  autoChoice(st);
  benchButtons();
}

const megabytes = (mb) => (mb == null ? "—" : mb >= 1000 ? (mb / 1000).toFixed(1) + " GB" : Math.round(mb) + " MB");

// What Auto picked for the tree built last, and why (#569).
function autoChoice(st) {
  const line = $("auto-choice"), c = st.auto_choice;
  let text = "";
  if (st.device === "auto" && c?.device === "hybrid" && st.tree) {
    // a flop tree: by the benchmark's times, or without them, as the solve shares the turns out by their speeds (#582)
    const size = c.megabytes != null ? ` (${megabytes(c.megabytes)})` : "";
    const by = c.speedup != null ? `, about ${c.speedup.toFixed(2)}× faster than the CPU alone` : "";
    text = `For this tree${size} Auto chose the CPU and GPU together${by}: ${c.why}.`;
    if (st.active_device === "cpu") text += " This solve runs on the CPU only.";
  } else if (st.device === "auto" && benchShown) {
    if (!benchShown.profiled) {
      text = benchRunning && benchShown.automatic
        ? "Auto is measuring this PC's CPU and GPU in the background. Until it has, it uses the CPU."
        : benchRunning ? "Auto uses the CPU until the benchmark below finishes."
        : "Auto measures this PC's CPU and GPU by itself once nothing has been solving for a few seconds, and stops for any solve. Until then it uses the CPU.";
    }
    else if (c && st.tree) {
      const size = c.megabytes != null ? ` (${megabytes(c.megabytes)})` : "";
      const by = c.speedup != null && c.device === "gpu" ? `, about ${c.speedup.toFixed(2)}× faster`
        : c.speedup != null && c.speedup < 1 ? `, about ${(1 / c.speedup).toFixed(2)}× faster` : "";
      text = `For this tree${size} Auto chose the ${deviceName(c.device)}${by}: ${c.why}.`;
      if (c.device === "gpu" && st.active_device === "cpu") text += " It does not fit the GPU's memory, so it solves on the CPU.";
      // a flop tree the GPU cannot take alone solves on both (the solver's device message says why)
      if (c.device === "gpu" && st.active_device === "hybrid") text += " It does not fit the GPU alone, so the CPU takes part of it.";
    } else text = "Auto picks the device when you build a tree.";
  }
  line.textContent = text;
  line.classList.toggle("hidden", !text);
}

// ---- the device benchmark (#569): which device solves faster on this machine ----
let benchRunning = false, benchTimer = null, currentDevice = "cpu", mainSolving = false, benchShown = null;
const $ = (id) => document.getElementById(id);
const deviceName = (d) => (d === "gpu" ? "GPU" : d === "hybrid" ? "CPU and GPU together" : "CPU");
// "the CPU and the two together", capitalized
const listNames = (ds) => {
  const names = ds.map((d) => (d === "hybrid" ? "the two together" : "the " + deviceName(d)));
  const text = names.length > 2 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names.join(" and ");
  return text[0].toUpperCase() + text.slice(1);
};
// a row's fastest device, and by how much over the next fastest
function fastest(r, hybrid) {
  const time = { cpu: r.cpu };
  if (!r.gpu_note) time.gpu = r.gpu;
  if (hybrid && !(r.hybrid_note && r.hybrid == null)) time.hybrid = r.hybrid;   // else: the CPU's own time
  const ds = Object.keys(time);
  if (ds.length < 2) return "CPU either way";
  if (ds.some((d) => time[d] == null)) return "…";
  ds.sort((a, b) => time[a] - time[b]);
  const [best, next] = ds;
  if (time[next] < 1.05 * time[best]) return "about even";
  return `${best === "hybrid" ? "Both" : deviceName(best)} ${(time[next] / time[best]).toFixed(2)}×`;
}
const seconds = (s) => (s == null ? "—" : s >= 90 ? "90 s or more" : s >= 10 ? s.toFixed(1) + " s" : s.toFixed(2) + " s");

function benchButtons() {
  $("bench-start").disabled = benchRunning || mainSolving;
  $("bench-start").title = mainSolving && !benchRunning ? "Stop the solve first: it would slow down both devices" : "";
  $("bench-cancel").classList.toggle("hidden", !benchRunning);
  const rec = benchShown?.recommendation;
  const apply = $("bench-apply");
  apply.classList.toggle("hidden", benchRunning || !rec || rec.device === currentDevice || currentDevice === "auto");
  if (rec) apply.textContent = `Use the ${deviceName(rec.device)}`;
}

function renderBench(st) {
  benchShown = st;
  benchRunning = !!st.running;
  $("bench-progress").classList.toggle("hidden", !benchRunning);
  $("bench-bar-fill").style.width = st.total ? `${Math.round((100 * st.done) / st.total)}%` : "0";
  $("bench-step").textContent = benchRunning ? `${st.step || "Running"}… (${st.done} of ${st.total} solves)` : "";
  const rows = (st.results || []).filter((r) => r.cpu != null || r.gpu != null || r.hybrid != null || r.gpu_note);
  // the CPU and GPU together: timed on flop trees where the solver offers them (#582)
  const hybrid = rows.some((r) => "hybrid" in r);
  $("bench-hybrid-head").classList.toggle("hidden", !hybrid);
  $("bench-hybrid-intro").classList.toggle("hidden", !st.hybrid);
  $("bench-table").classList.toggle("hidden", !rows.length);
  $("bench-rows").replaceChildren(...rows.map((r) => {
    const tr = document.createElement("tr");
    const cells = [r.tree, megabytes(r.megabytes), r.gpu_note && r.cpu == null ? "not timed" : r.cpu == null ? "…" : seconds(r.cpu),
      r.gpu_note ? "doesn't fit" : seconds(r.gpu)];
    if (hybrid) cells.push(r.hybrid_note && r.hybrid == null ? "CPU only" : r.hybrid == null ? "…" : seconds(r.hybrid));
    cells.push(fastest(r, hybrid));
    cells.forEach((text, i) => {
      const td = tr.insertCell();
      td.textContent = text;
      if (hybrid && i === 4 && r.hybrid_note && r.hybrid == null) td.title = `The solver said: ${r.hybrid_note}`;
    });
    return tr;
  }));
  const unfit = rows.filter((r) => r.gpu_note);
  $("bench-unfit").classList.toggle("hidden", !unfit.length);
  $("bench-unfit").title = unfit.length ? `The solver said: ${unfit[0].gpu_note}` : "";
  const names = (rs) => `${rs.map((r) => r.tree).join(" and ")} ${rs.length > 1 ? "do" : "does"}`;
  const together = unfit.filter((r) => r.hybrid != null), alone = unfit.filter((r) => r.hybrid == null);
  $("bench-unfit").textContent = [
    alone.length ? `${names(alone)} not fit the GPU's memory, so ${alone.length > 1 ? "they solve" : "it solves"} on the CPU whichever device is set.` : "",
    together.length ? `${names(together)} not fit the GPU's memory alone: with the GPU set, ${together.length > 1 ? "they solve" : "it solves"} on the CPU, while the CPU and GPU together take ${together.length > 1 ? "them" : "it"}.` : "",
  ].filter(Boolean).join(" ");
  const rec = st.recommendation, verdict = $("bench-verdict");
  verdict.classList.toggle("hidden", !rec || benchRunning);
  if (rec) {
    const when = st.finished ? ` (measured ${new Date(st.finished * 1000).toLocaleString()})` : "";
    const timed = ["cpu", "gpu", "hybrid"].filter((d) => rec[d] != null);
    const totals = timed.map((d) => `${seconds(rec[d])} ${d === "hybrid" ? "on both together" : "on the " + deviceName(d)}`);
    const all = totals.length > 2 ? `${totals.slice(0, -1).join(", ")} and ${totals.at(-1)}` : totals.join(", ");
    const are = rec.device === "hybrid" ? "are" : "is";
    verdict.textContent = rec.verdict === "gpu_unfit"
      ? `None of these trees fit the GPU's memory, so the CPU is the device to use${when}.`
      : rec.verdict === "same"
      ? `${listNames(rec.tied || timed)} took about as long (${all} in all). ${(rec.tied || timed).length > 2 ? "Any" : "Either"} is fine${when}.`
      : `The ${deviceName(rec.device)} ${are} ${rec.ratio.toFixed(2)}× faster ${timed.length > 2 ? "than the next fastest on the trees that fit the GPU" : "on the trees that fit both"}: ${all} in all${when}.`
        + (currentDevice === "auto" ? " Auto picks for each tree by its size." : rec.device === currentDevice ? " It is already selected." : "");
  }
  const error = st.error && st.error !== "cancelled" ? st.error : "";
  $("bench-error").classList.toggle("hidden", !error);
  $("bench-error").textContent = error ? `The benchmark stopped: ${error}` : "";
  benchButtons();
}

async function pollBench() {
  clearTimeout(benchTimer);
  try {
    renderBench(await get("/api/device/benchmark"));   // with no run this session, the saved profile
    const st = benchShown;
    if (st.running) benchTimer = setTimeout(pollBench, 1000);
  } catch (e) { benchTimer = setTimeout(pollBench, 3000); }
}

function initBench() {
  $("bench-start").onclick = async () => {
    try { renderBench(await post("/api/device/benchmark")); pollBench(); }
    catch (e) { fail(e); }
  };
  $("bench-cancel").onclick = async () => {
    try { renderBench(await post("/api/device/benchmark/cancel")); } catch (e) { fail(e); }
  };
  $("bench-apply").onclick = async () => {
    const device = benchShown?.recommendation?.device;
    if (!device) return;
    $("bench-apply").disabled = true;
    try {
      await post("/api/device", { device });
      currentDevice = device;
      $("solve-device").value = device;
      renderBench(benchShown);
    } catch (e) { fail(e); }
    finally { $("bench-apply").disabled = false; }
  };
  // Auto with nothing measured: measure now, unless a solve is running
  $("solve-device").addEventListener("change", (e) => {
    if (e.target.value === "auto" && !benchShown?.profiled && !benchRunning && !mainSolving) $("bench-start").click();
  });
  pollBench();
}

const smartTreeModes = { off: false, medium: true, strong: "single" };

function smartTreeLevel() {
  const level = prefs.get("smart-tree-level", null);
  if (Object.hasOwn(smartTreeModes, level)) return level;
  if (prefs.get("smart-tree", true) !== true) return "off";
  return prefs.get("river-sizing", "adaptive") === "single" ? "strong" : "medium";
}

export function smartTree() {
  return smartTreeModes[smartTreeLevel()];
}

/* Auto trees (autotree.js, #695): the Tree card's Auto / Manual switch with Auto collapsing the card,
 * Browse opening at 1.5% of the pot while an Auto tree solves on, and the Sizes button naming the
 * sizes at a decision as the accent button. Off, the Tree card is the sizes table, solves run to their
 * target before Browse opens, and Sizes is a plain button. */
export function autoTrees() {
  return prefs.get("auto-trees", true) !== false;
}

/** An Auto tree is what Build builds: the setting on and the Tree card on Auto, with the preflop line's
 *  pot type (build.js keeps "tree-auto-on"). */
export function autoTreeMode() {
  return autoTrees() && prefs.get("tree-auto-on", false) === true;
}

export function flopStability() {
  return prefs.get("flop-stability", false) === true;
}

export function initSettings() {
  const stability = document.getElementById("flop-stability");
  stability.checked = flopStability();
  stability.onchange = () => prefs.set("flop-stability", stability.checked);
  const auto = document.getElementById("auto-trees");
  auto.checked = autoTrees();
  auto.onchange = () => {
    prefs.set("auto-trees", auto.checked);
    window.dispatchEvent(new Event("auto-trees"));   // build.js redraws the Tree card
  };
  const smart = document.getElementById("smart-tree");
  smart.value = smartTreeLevel();
  smart.onchange = () => prefs.set("smart-tree-level", smart.value);
  const help = document.getElementById("smart-tree-help");
  const tip = document.getElementById("smart-tree-tip");
  const row = help.parentElement;
  let pinned = false;
  const showHelp = (open) => {
    if (!open) pinned = false;
    tip.hidden = !open;
    help.setAttribute("aria-expanded", String(open));
  };
  row.onpointerenter = (e) => { if (e.pointerType !== "touch") showHelp(true); };
  row.onpointerleave = () => { if (!row.contains(document.activeElement)) showHelp(false); };
  row.addEventListener("focusin", () => showHelp(true));
  row.addEventListener("focusout", (e) => { if (!row.contains(e.relatedTarget)) showHelp(false); });
  help.onclick = () => { help.focus(); pinned = !pinned; showHelp(pinned); };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !tip.hidden) showHelp(false); });
  initBench();
  const device = document.getElementById("solve-device");
  device.onchange = async () => {
    savingDevice = true;
    device.disabled = true;
    try { await post("/api/device", { device: device.value }); }
    catch (e) { fail(e); }
    finally { savingDevice = false; device.disabled = false; }
  };
  for (const key of fields) {
    const field = input(key);
    field.value = prefs.get("drill-" + key, field.defaultValue);
    if (!field.checkValidity()) field.value = field.defaultValue;
    field.oninput = () => {
      const valid = field.checkValidity();
      field.classList.toggle("invalid", !valid);
      if (valid) prefs.set("drill-" + key, Number(field.value));
    };
  }
}
