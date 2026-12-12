// Run the Tree page against its markup and controlled server replies (#520, #742).
// usage: node viewer/test_build_page_js.mjs

let fails = 0;
const check = (cond, msg) => { console.log((cond ? "  ok: " : "  FAIL: ") + msg); if (!cond) fails++; };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const is = (got, want, msg) => check(same(got, want), same(got, want) ? msg : `${msg}: it is ${JSON.stringify(got)}, not ${JSON.stringify(want)}`);
// An error in the page's code after an await is a rejected promise nobody waits for: jsc drops it
// without a word and node ends the run on it. Both are asked to hand it over; the list is checked at the end.
const dropped = [];
if (typeof setUnhandledRejectionCallback === "function") setUnhandledRejectionCallback((promise, why) => dropped.push(String(why)));   // jsc
else process.on("unhandledRejection", (why) => dropped.push(String(why)));

/* ------------------------------------------------------------------ the stub document */

// It has what the build page touches and nothing else. Anything else the page reads, sets or calls
// is noted in `unknown` and throws. The list is checked at the end as well: the page catches some
// errors itself and shows them as a server's.
const unknown = [];
function refuse(what) { unknown.push(what); throw new Error(`the stub document has no ${what}`); }

/** What ends the test where it stands: the page does not do what the next step needs, or does not stop. */
class Stopped extends Error {}
// Bound loops that keep touching the document. The server stub below also
// stops repeated requests between user actions.
const WORK_LIMIT = 2e6;
let work = 0;
function counted() {
  if (++work <= WORK_LIMIT) return;
  net.stopped ||= `the page read and wrote the document ${WORK_LIMIT.toLocaleString("en-US")} times without finishing`;
  throw new Stopped(net.stopped);
}

const NODE = Symbol("node");   // a stub element's own record, for this file
const VOID = new Set(["meta", "link", "input", "br", "hr", "img"]);   // the page's tags that have no end tag
// What an element of a tag has besides what every element has, as a new one holds it.
const OWN = {
  select: () => ({ onchange: null, disabled: false }),
  input: () => ({ type: "text", value: "", checked: false, disabled: false, placeholder: "", min: "", max: "", oninput: null, onchange: null }),
  textarea: () => ({ value: "", placeholder: "" }),
  button: () => ({ type: "submit", disabled: false }),
  th: () => ({ rowSpan: 1 }),
  td: () => ({ rowSpan: 1 }),
};
const root = { tag: "#document", kids: [], up: null, on: {} };
const byId = new Map();
const newNode = (tag) => ({
  tag, kids: [], up: null, id: "", cls: "", title: "", onclick: null, data: {}, attrs: {}, on: {},
  own: OWN[tag] ? OWN[tag]() : {}, style: { setProperty(k, v) { this[k] = v; } }, face: null,
});
const face = (n) => (n.face ||= new Proxy(n, handler));

const text = (n) => n.kids.map((k) => (typeof k === "string" ? k : text(k))).join("");
function unlink(n) { if (n.up) { n.up.kids = n.up.kids.filter((k) => k !== n); n.up = null; } }
function link(parent, n) { unlink(n); n.up = parent; parent.kids.push(n); }
function clear(n) {
  for (const k of n.kids) if (typeof k !== "string") k.up = null;
  n.kids = [];
  if (n.tag === "select") delete n.own.chosen;
}
/** What the page appends: an element, or text. */
function attach(parent, x) {
  if (typeof x === "string" || typeof x === "number") { parent.kids.push(String(x)); return; }
  const n = x && x[NODE];
  if (!n) refuse(`way to append ${x} to <${parent.tag}>`);
  link(parent, n);
}
/** The elements under n, in the order of the document. */
function under(n, out = []) {
  for (const k of n.kids) if (typeof k !== "string") { out.push(k); under(k, out); }
  return out;
}

// The value of a form field, as a browser holds it.
const NUMBER = /^-?(\d+|\d*\.\d+)([eE][-+]?\d+)?$/;   // what an <input type=number> keeps; anything else reads ""
const options = (n) => under(n).filter((k) => k.tag === "option");
const optionValue = (o) => ("value" in o.own ? o.own.value : text(o));
const VALUE = {
  input: {
    get: (n) => n.own.value,
    set: (n, v) => {
      const s = String(v);
      if (n.own.type === "range" && !(NUMBER.test(s) && Number(s) >= Number(n.own.min) && Number(s) <= Number(n.own.max))) refuse(`rounding of "${s}" into a slider's range`);
      n.own.value = n.own.type === "number" && !NUMBER.test(s) ? "" : s;
    },
  },
  textarea: { get: (n) => n.own.value, set: (n, v) => { n.own.value = String(v); } },
  option: { get: optionValue, set: (n, v) => { n.own.value = String(v); } },
  // a select reads its chosen option, the first one until one is chosen; a value none of them has chooses none
  select: {
    get: (n) => { const os = options(n), o = n.own.chosen === null ? null : os.includes(n.own.chosen) ? n.own.chosen : os[0]; return o ? optionValue(o) : ""; },
    set: (n, v) => { n.own.chosen = options(n).find((o) => optionValue(o) === String(v)) || null; },
  },
};

const classes = (n) => n.cls.split(/\s+/).filter(Boolean);
function classList(n) {
  const add = (...cs) => { n.cls = [...new Set([...classes(n), ...cs])].join(" "); };
  const remove = (...cs) => { n.cls = classes(n).filter((c) => !cs.includes(c)).join(" "); };
  return {
    add, remove, contains: (c) => classes(n).includes(c),
    toggle: (c, on) => { const want = on === undefined ? !classes(n).includes(c) : !!on; (want ? add : remove)(c); return want; },
  };
}

// Selectors: a tag, #id, .class, [attr=value], :not(...) of these, and descendants by spaces.
const camel = (s) => s.replace(/-([a-z])/g, (_, c) => c.toUpperCase());
function attr(n, name) {
  if (name.startsWith("data-")) { const k = camel(name.slice(5)); return k in n.data ? String(n.data[k]) : null; }
  if (name === "type" && "type" in n.own) return n.own.type;
  return name in n.attrs ? n.attrs[name] : null;
}
function compound(sel) {
  const tests = [];
  let rest = sel;
  const take = (re, test) => { const m = re.exec(rest); if (m) { rest = rest.slice(m[0].length); tests.push(test(m)); } return !!m; };
  take(/^[a-z][a-z0-9]*/, (m) => (n) => n.tag === m[0]);
  while (rest) {
    if (take(/^#([\w-]+)/, (m) => (n) => n.id === m[1])) continue;
    if (take(/^\.([\w-]+)/, (m) => (n) => classes(n).includes(m[1]))) continue;
    if (take(/^\[([\w-]+)=(?:"([^"]*)"|([\w-]+))\]/, (m) => (n) => attr(n, m[1]) === (m[2] ?? m[3]))) continue;
    if (take(/^:not\(([^()]+)\)/, (m) => { const inner = compound(m[1]); return (n) => !inner(n); })) continue;
    refuse(`way to read the selector "${sel}"`);
  }
  return (n) => tests.every((t) => t(n));
}
function matcher(sel) {
  if (sel.includes(",")) {
    const any = sel.split(",").map(matcher);
    return (n) => any.some((matches) => matches(n));
  }
  const parts = String(sel).trim().split(/\s+/).map(compound);
  return (n) => {
    if (!parts[parts.length - 1](n)) return false;
    let i = parts.length - 2;
    for (let a = n.up; a && a !== root && i >= 0; a = a.up) if (parts[i](a)) i--;
    return i < 0;
  };
}
const within = (n, sel) => under(n).filter(matcher(sel));
/** What querySelectorAll gives: a list to walk, not an array. */
const list = (nodes) => { const faces = nodes.map(face); return { length: faces.length, forEach: (f) => faces.forEach((x, i) => f(x, i)), [Symbol.iterator]: () => faces[Symbol.iterator]() }; };

// What every element has: read (get), set, or called (fn).
const COMMON = {
  offsetHeight: { get: () => 0 },
  firstElementChild: { get: (n) => { const child = n.kids.find((x) => typeof x !== "string"); return child ? face(child) : null; } },
  removeAttribute: { fn: (n, name) => { delete n.attrs[name]; } },
  setAttribute: { fn: (n, key, value) => setAttr(n, key, String(value)) },
  id: { get: (n) => n.id, set: (n, v) => setAttr(n, "id", String(v)) },
  className: { get: (n) => n.cls, set: (n, v) => { n.cls = String(v); } },
  title: { get: (n) => n.title, set: (n, v) => { n.title = String(v); } },
  onclick: { set: (n, v) => { n.onclick = v; } },
  spellcheck: { set: (n, v) => { n.attrs.spellcheck = String(v); } },
  dataset: { get: (n) => n.data },
  style: { get: (n) => n.style },
  classList: { get: classList },
  textContent: { get: text, set: (n, v) => { clear(n); if (v != null && String(v) !== "") n.kids.push(String(v)); } },
  innerHTML: { set: (n, v) => { clear(n); parseInto(n, String(v)); } },
  firstChild: { get: (n) => (!n.kids.length ? null : typeof n.kids[0] === "string" ? refuse("text as a first child") : face(n.kids[0])) },
  append: { fn: (n, ...xs) => { for (const x of xs) attach(n, x); } },
  appendChild: { fn: (n, x) => { attach(n, x); return x; } },
  replaceChildren: { fn: (n, ...xs) => { clear(n); for (const x of xs) attach(n, x); } },
  remove: { fn: unlink },
  closest: { fn: (n, sel) => { const ok = matcher(sel); for (let a = n; a && a !== root; a = a.up) if (ok(a)) return face(a); return null; } },
  querySelector: { fn: (n, sel) => { const f = within(n, sel)[0]; return f ? face(f) : null; } },
  querySelectorAll: { fn: (n, sel) => list(within(n, sel)) },
  addEventListener: { fn: (n, type, f) => { (n.on[type] ||= []).push(f); } },
};
const handler = {
  get(n, k) {
    if (k === NODE) return n;
    if (typeof k === "symbol") return undefined;
    counted();
    const c = COMMON[k];
    if (c && c.fn) return (...a) => c.fn(n, ...a);
    if (c && c.get) return c.get(n);
    if (k === "value" && VALUE[n.tag]) return VALUE[n.tag].get(n);
    if (!c && k in n.own) return n.own[k];
    return refuse(`.${k} to read on <${n.tag}>`);
  },
  set(n, k, v) {
    counted();
    const c = COMMON[k];
    if (c && c.set) c.set(n, v);
    else if (k === "value" && VALUE[n.tag]) VALUE[n.tag].set(n, v);
    else if (!c && k in n.own) n.own[k] = typeof n.own[k] === "boolean" ? !!v : typeof n.own[k] === "string" ? String(v) : v;
    else refuse(`.${String(k)} to set on <${n.tag}>`);
    return true;
  },
};

// The markup, as the page writes it: tags with attributes (name="value", or a name alone), text,
// comments, &amp; the only entity. A script's text is not markup. Anything that does not fit (a tag
// left open, a bare "<", another entity) throws.
const decode = (s) => s.replace(/&([a-z0-9#]+);/gi, (all, name) => (name === "amp" ? "&" : refuse(`entity ${all}`)));
function setAttr(n, name, v) {
  if (name === "id") { n.id = v; if (!byId.has(v)) byId.set(v, n); }
  else if (name === "class") n.cls = v;
  else if (name === "title") n.title = v;
  else if (name.startsWith("data-")) n.data[camel(name.slice(5))] = v;
  else if (name === "value" && VALUE[n.tag]) VALUE[n.tag].set(n, v);
  else if (name in n.own) n.own[name] = typeof n.own[name] === "boolean" ? true : v;
  else n.attrs[name] = v;
}
function parseInto(parent, html) {
  const token = /<!--[\s\S]*?-->|<!doctype[^>]*>|<\/([a-z][a-z0-9]*)\s*>|<([a-z][a-z0-9]*)((?:\s+[^\s=>\/"]+(?:="[^"]*")?)*)\s*(\/?)>|[^<]+/giy;
  let at = parent;
  for (let pos = 0; pos < html.length;) {
    token.lastIndex = pos;
    const m = token.exec(html);
    if (!m) throw new Error(`the stub document cannot read the markup at: ${html.slice(pos, pos + 60)}`);
    pos = token.lastIndex;
    if (m[1]) {
      if (at === parent || at.tag !== m[1].toLowerCase()) throw new Error(`markup: </${m[1]}> where <${at.tag}> is open`);
      at = at.up;
    } else if (m[2]) {
      const n = newNode(m[2].toLowerCase());
      const attrs = [...m[3].matchAll(/([^\s=>\/"]+)(?:="([^"]*)")?/g)].map((a) => [a[1].toLowerCase(), decode(a[2] ?? "")]);
      attrs.sort((a, b) => (b[0] === "type") - (a[0] === "type"));   // the type first: it decides what a value may be
      for (const [name, v] of attrs) setAttr(n, name, v);
      link(at, n);
      if (n.tag === "script") {
        const end = html.indexOf("</script>", pos);
        if (end < 0) throw new Error("markup: <script> is not closed");
        pos = end + "</script>".length;
      } else if (!VOID.has(n.tag) && !m[4]) at = n;
    } else if (m[0][0] !== "<") at.kids.push(decode(m[0]));
  }
  if (at !== parent) throw new Error(`markup: <${at.tag}> is not closed`);
}

/** An object of the page's world that has `members` and refuses anything else. */
const only = (name, members) => new Proxy(members, { get: (t, k) => { counted(); return typeof k === "symbol" || k in t ? t[k] : refuse(`${name}.${k}`); } });
const attached = (n) => { for (; n; n = n.up) if (n === root) return true; return false; };
const stubDocument = only("document", {
  activeElement: null,
  getElementById: (id) => { const n = byId.get(String(id)); return n && attached(n) ? face(n) : null; },
  querySelector: (sel) => { const f = within(root, sel)[0]; return f ? face(f) : null; },
  querySelectorAll: (sel) => list(within(root, sel)),
  createElement: (tag) => face(newNode(String(tag).toLowerCase())),
  addEventListener: (type, f) => { (root.on[type] ||= []).push(f); },
});
const stored = new Map();   // what an earlier visit left in the browser
const stubStorage = only("localStorage", {
  getItem: (k) => (stored.has(String(k)) ? stored.get(String(k)) : null),
  setItem: (k, v) => { stored.set(String(k), String(v)); },
});

// Hold page timers (e.g. toast removal) while inspecting each response.
let timer = 0;
const stubSetTimeout = () => ++timer;
const stubClearTimeout = () => {};

/* ------------------------------------------------------------------ the stub server */
let refuseEstimate = false, refuseBuild = false;
function serve({ method, url }) {
  switch (method + " " + url) {
    case "GET /api/library/list?kind=preflop": return [200, { entries: [] }];
    case "POST /api/generate": return [200, { lines: 17 }];
    case "GET /api/estimate": return refuseEstimate ? [400, {error:"no estimate"}] : [200, {text:"Estimated memory: 51.25 MB"}];
    case "POST /api/build": return refuseBuild ? [400, {error:"<b>too large</b>"}] : [200, {node_count:"TOTAL: 729"}];
    case "POST /api/solve": return [200, {preview:false}];
  }
}
// fetch of the page. A request waits until the test answers it, so the page can be read while it
// waits. A loop in the page that never ends shows here as a request with no fixed answer, or as one
// the page already made since the user last did something. Such a request is never answered (the
// loop stops there, at a count of one) and `net.stopped` says why: the test fails on it at its next step.
const net = { waiting: [], seen: new Set(), stopped: null };
const never = new Promise(() => {});
function stubFetch(url, opts = {}) {
  const method = opts.method || "GET", body = opts.body === undefined ? null : JSON.parse(opts.body);
  const name = url.split("/").pop(), key = JSON.stringify([method, url, body]), reply = serve({ method, url });
  const stop = (why) => { net.stopped ||= why; return never; };
  if (!reply) return stop(`the page asked for "${name}" (${method} ${url}${body ? " " + JSON.stringify(body) : ""}), which has no fixed answer`);
  if (net.seen.has(key)) return stop(`the page asked for "${name}" a second time with nothing done in between: a loop that would not end`);
  net.seen.add(key);
  const [status, data] = reply;
  return new Promise((resolve) => net.waiting.push({
    name, body, send: () => resolve({ ok: status < 400, status, json: () => Promise.resolve(JSON.parse(JSON.stringify(data))) }),
  }));
}

/* ------------------------------------------------------------------ what the test does to the page */

const realSetTimeout = setTimeout;
/** Lets the page run until it waits for an answer or a timer: every promise that can go on, has. */
const settle = () => new Promise((r) => realSetTimeout(r, 0));
const waiting = () => net.waiting.map((r) => r.name);
const alive = () => { if (net.stopped) throw new Stopped(net.stopped); };

/** The server answers the request `name` the page waits for, and the page runs on. Without such a
 *  request the test stops: `why` says what the page should have asked for. */
async function answer(name, why = "") {
  alive();
  const i = net.waiting.findIndex((r) => r.name === name);
  if (i < 0) throw new Stopped(`the page does not ask for "${name}"${why ? ` (${why})` : ""}: it waits for ${waiting().length ? waiting().map((w) => `"${w}"`).join(", ") : "nothing"}`);
  const [r] = net.waiting.splice(i, 1);
  r.send();
  await settle();
  alive();
  return r;
}

/** An event of the user's on an element: its own handler and the listeners up to the document. */
function fire(target, type) {
  const ev = { type, target, preventDefault() {} };
  for (let n = target[NODE]; n; n = n.up) {
    const own = type === "click" ? n.onclick : n.own && n.own[`on${type}`];
    if (typeof own === "function") own(ev);
    for (const f of n.on[type] || []) f(ev);
  }
}
function press(button) {
  if (button.disabled) throw new Stopped(`the button "${button.textContent}" is disabled, so it cannot be pressed`);
  net.seen.clear();
  fire(button, "click");
  alive();
}
function type(input, value) {
  if (input.disabled) throw new Stopped(`the field #${input.id} is disabled, so nothing can be typed in it`);
  net.seen.clear();
  input.value = value;
  fire(input, "input");
  alive();
}
/* ------------------------------------------------------------------ the page */

async function pageMarkup() {
  if (typeof readFile === "function") {   // jsc has no file module, and a readFile of its own
    const dir = decodeURIComponent(import.meta.url.replace(/^file:\/\//, "").replace(/[^/]*$/, ""));
    return readFile(`${dir}static/index.html`);
  }
  const { readFileSync } = await import("node:fs");
  return readFileSync(new URL("./static/index.html", import.meta.url), "utf8");
}

try {
  parseInto(root, await pageMarkup());
  stored.set("ws-preflop", JSON.stringify({ stack: "5", limp: false, depth: "turn" }));
  stored.set("ws-build", JSON.stringify({ board: "Js8h4d", pot: 200, stack: 900, accuracy: 0.3 }));
  for (const [name, value] of Object.entries({
    document: stubDocument, window: only("window", { addEventListener() {} }), localStorage: stubStorage,
    getComputedStyle: () => ({ transform: "none" }), matchMedia: () => ({ matches: true }),
    fetch: stubFetch, setTimeout: stubSetTimeout, clearTimeout: stubClearTimeout,
  })) Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });

  // The modules as the page loads them (a name one of them imports and another does not export
  // fails here, as it does in a browser). app.js is not loaded: it starts every view of the page.
  let initHands, initBuild;
  try {
    ({ initHands } = await import("./static/cards.js"));
    ({ initBuild } = await import("./static/build.js"));
  } catch (e) {
    throw new Stopped(`the build page's modules do not load: ${e}`);
  }
  check(typeof initBuild === "function", "build.js and its dependencies load together");

  const $ = (id) => stubDocument.getElementById(id) || refuse(`#${id} in the page`);
  const line = () => ($("build-info").querySelector(".err") ? "error: " : "") + $("build-info").textContent;
  // ---- the page opens
  const cards = [], order = [], built = [];
  for (const r of "23456789TJQKA") for (const s of "cdhs") cards.push(r + s);
  for (let i = 1; i < 52; i++) for (let j = 0; j < i; j++) order.push(cards[i] + cards[j]);
  initHands(order);   // app.js: the solver's order of the 1326 hands, before any view is set up
  initBuild({ built: (info) => built.push(info) });
  const build = $("btn-build"), solve = $("btn-solve"), resume = $("btn-resume");
  const busy = () => [build.disabled, solve.disabled, resume.disabled];
  const state = () => $("build-state").textContent;
  is(waiting(), ["list?kind=preflop"], "the saved tree opens without consulting an obsolete preflop form");
  await answer("list?kind=preflop");
  is([state(), busy()], ["not built", [false, false, true]], "Resume starts disabled");
  press(build);
  is([waiting(), busy()], [["generate"], [true, true, true]], "generating disables all three buttons");
  const { body: form } = await answer("generate");
  is([form.board, form.pot, form.stack], ["Js8h4d", 200, 900], "Generate uses the saved board, pot and stack");
  check(form.range_oop && form.range_ip, "both ranges reach Generate");
  is(waiting(), ["estimate"], "the page estimates the generated tree before building");
  await answer("estimate");
  is([line(), waiting()], ["17 lines · about 51.25 MB — building…", ["build"]], "the estimate appears during the build");
  await answer("build");
  is([line(), state(), built.length], ["Built: 729 nodes · 51.25 MB", "built", 1], "the built node count and estimate share the result line");
  is(busy(), [false, false, false], "building enables Resume");
  type($("f-pot"), "400");
  is(state(), "changed — rebuild", "editing the pot marks the tree out of date");
  is(JSON.parse(stored.get("ws-build")).pot, 400, "the page saves the edited pot");
  press(resume);
  is((await answer("solve")).body.accuracy, 0.6, "Resume takes 0.3% of the built pot even after an edit");

  refuseEstimate = true;
  press(solve);
  is((await answer("generate")).body.pot, 400, "Build and solve generates the edited tree");
  await answer("estimate");
  is(line(), "17 lines — building…", "a refused estimate clears the previous size and still allows a build");
  await answer("build");
  is([line(), built.length, waiting()], ["Built: 729 nodes", 2, ["solve"]], "a successful build starts one solve");
  is((await answer("solve")).body.accuracy, 1.2, "the new solve takes 0.3% of the new pot");

  refuseEstimate = false;
  refuseBuild = true;
  press(solve);
  await answer("generate");
  await answer("estimate");
  await answer("build");
  is(line(), "error: <b>too large</b>", "the server error is shown as text");
  is([built.length, waiting(), build.disabled, solve.disabled], [2, [], false, false], "a failed build allows retry and starts no solve");
  press($("board-clear"));
  press(build);
  is([line(), waiting()], ["error: Pick at least a flop (3 cards).", []], "an empty board cannot be submitted");
  is(net.stopped, null, "every request the page made had a fixed answer, and none was made twice in one go");
} catch (e) {
  check(false, e instanceof Stopped ? e.message : `the test stopped on an error: ${e}${e && e.stack ? ` at ${String(e.stack).split("\n").slice(0, 3).join(" < ")}` : ""}`);
}
is(unknown, [], "the page touched nothing the stub document does not have");
await settle();
is(dropped, [], "no error of the page's code was left uncaught");

console.log(fails ? `${fails} FAILED` : "ALL PASSED");
process.exit(fails ? 1 : 0);
