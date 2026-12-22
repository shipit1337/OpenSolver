#!/usr/bin/env python3
"""The viewer's Simplify view: protocol profiles, flop-texture rule sets and flop database runs over
tools/simplify_batch.py.

Everything lives in one workspace folder (default ~/.wsolver/simplify): profiles/*.json (one side's
simplification settings each), database.json (the tree, flops, texture rules in priority order, default
profiles, settings) and results/. The same files work from the command line:
    python3 tools/simplify_batch.py run ~/.wsolver/simplify/database.json

Endpoints (GET unless marked POST):
    /api/simplify/state                  workspace, profiles, database, flop files, run status, summary
    /api/simplify/profile        POST    {profile: {...}, old_name?}  save (rename with old_name)
    /api/simplify/profile_delete POST    {name}
    /api/simplify/database       POST    {database: {...}}  save
    /api/simplify/rule_profile   POST    {name, rules: {size_rules, default_size, ...}}  save a rule profile
    /api/simplify/rule_profile_delete POST {name}  (moved to rule_profiles/deleted/)
    /api/simplify/results                how many saved trees the database run has per side (Drill's source)
    /api/simplify/plan           POST    {}  which profile each flop gets (no solving)
    /api/simplify/run            POST    {only?: "Ks7d2c,..."}  start the batch in the background
    /api/simplify/stop           POST    {}
"""

import collections
import csv
import json
import os
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(os.path.dirname(HERE), "tools")
sys.path.insert(0, TOOLS)
import simplify_batch as sb  # noqa: E402

import server as vsrv  # noqa: E402

DEFAULT_DB = {
    "spot": "", "flops": "", "profiles_dir": "profiles", "sides": ["IP", "OOP"], "full": True,
    "textures": [], "size_rules": {}, "default_size": {"IP": "", "OOP": ""}, "default_river": {"IP": "best", "OOP": "best"}, "method": {"IP": "protocol", "OOP": "protocol"}, "schemes": [], "default_profiles": {"IP": "full", "OOP": "full"}, "out": "results",
    "settings": {"search_accuracy": 1.0, "accuracy": 0.3, "threads": 0, "algorithm": "",
                 "info_freq": "auto", "after_build": [], "save": "no_rivers"},
}


def _clean_path(p) -> str:
    """A path as typed or pasted: Windows' "Copy as path" wraps it in quotes."""
    return str(p or "").strip().strip('"').strip("'").strip()


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_ " else "_" for c in name).strip() or "profile"


class SimplifyService:
    def __init__(self, workspace, solver_exe, flops_dir=""):
        self.ws = os.path.abspath(os.path.expanduser(workspace))
        self.solver_exe = solver_exe
        self.flops_dir = flops_dir
        os.makedirs(os.path.join(self.ws, "profiles"), exist_ok=True)
        self.mu = threading.Lock()
        self.proc = None
        self.log = collections.deque(maxlen=300)
        self.last_rc = None

    # ---- files
    @property
    def db_path(self):
        return os.path.join(self.ws, "database.json")

    def database(self) -> dict:
        if not os.path.exists(self.db_path):
            return json.loads(json.dumps(DEFAULT_DB))
        with open(self.db_path) as fh:
            db = json.load(fh)
        for k, v in DEFAULT_DB.items():
            db.setdefault(k, json.loads(json.dumps(v)))
        return db

    def profiles_dir(self, db=None) -> str:
        db = db or self.database()
        return os.path.join(self.ws, db.get("profiles_dir", "profiles"))

    def profiles(self) -> list[dict]:
        out = []
        d = self.profiles_dir()
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if fn.endswith(".json"):
                try:
                    with open(os.path.join(d, fn)) as fh:
                        p = json.load(fh)
                    p.setdefault("name", fn[:-5])
                    p["_file"] = fn
                    out.append(p)
                except (OSError, ValueError) as e:
                    out.append({"name": fn[:-5], "_file": fn, "_error": str(e), "streets": {}})
        return out

    def _profile_file(self, name):
        for p in self.profiles():
            if p["name"] == name:
                return os.path.join(self.profiles_dir(), p["_file"])
        return None

    def save_profile(self, b):
        prof = dict(b.get("profile") or {})
        prof.pop("_file", None)
        prof.pop("_error", None)
        name = str(prof.get("name", "")).strip()
        if not name or name == "full":
            raise vsrv.SolverError("a profile needs a name (and \"full\" is reserved)")
        prof["name"] = name
        try:
            sb.check_profile(prof, name)
        except ValueError as e:
            raise vsrv.SolverError(str(e))
        old = b.get("old_name") or name
        existing = self._profile_file(name)
        if existing and old != name:
            raise vsrv.SolverError(f"a profile named {name!r} already exists")
        oldf = self._profile_file(old)
        path = os.path.join(self.profiles_dir(), _safe_name(name) + ".json")
        with open(path + ".tmp", "w") as fh:
            json.dump(prof, fh, indent=1)
        os.replace(path + ".tmp", path)
        if oldf and os.path.abspath(oldf) != os.path.abspath(path):
            os.remove(oldf)
        if old != name:  # keep the database pointing at the renamed profile
            db = self.database()
            changed = False
            for rule in db.get("textures", []):
                for side, n in list(rule.get("profiles", {}).items()):
                    if n == old:
                        rule["profiles"][side] = name
                        changed = True
            for side, n in list(db.get("default_profiles", {}).items()):
                if n == old:
                    db["default_profiles"][side] = name
                    changed = True
            if changed:
                self._write_db(db)
        return {"ok": True}

    def delete_profile(self, b):
        f = self._profile_file(b.get("name", ""))
        if not f:
            raise vsrv.SolverError("no such profile")
        os.remove(f)
        return {"ok": True}

    # ---- rule profiles: the Flop texture rules card's whole setup (line rules, default sizes, river default,
    # method, sizing schemes), saved by name to load into another database (new ranges / spot) in one step
    RULE_KEYS = ("size_rules", "default_size", "default_river", "method", "schemes")

    @property
    def rule_dir(self):
        return os.path.join(self.ws, "rule_profiles")

    def rule_profiles(self) -> list[dict]:
        out = []
        d = self.rule_dir
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if fn.endswith(".json"):
                try:
                    with open(os.path.join(d, fn)) as fh:
                        p = json.load(fh)
                    p.setdefault("name", fn[:-5])
                    out.append(p)
                except (OSError, ValueError) as e:
                    out.append({"name": fn[:-5], "_error": str(e), "rules": {}})
        return out

    def save_rule_profile(self, b):
        name = str(b.get("name", "")).strip()
        rules = b.get("rules")
        if not name:
            raise vsrv.SolverError("a rule profile needs a name")
        if not isinstance(rules, dict):
            raise vsrv.SolverError("rules must be an object")
        rules = {k: rules[k] for k in self.RULE_KEYS if k in rules}
        try:
            sb.check_size_rules(rules)
        except ValueError as e:
            raise vsrv.SolverError(str(e))
        os.makedirs(self.rule_dir, exist_ok=True)
        path = os.path.join(self.rule_dir, _safe_name(name) + ".json")
        with open(path + ".tmp", "w") as fh:
            json.dump({"name": name, "rules": rules}, fh, indent=1)
        os.replace(path + ".tmp", path)
        return {"ok": True}

    def delete_rule_profile(self, b):
        name = str(b.get("name", ""))
        for p in self.rule_profiles():
            if p["name"] == name:
                # kept, not destroyed: moved to rule_profiles/deleted/ so it can be put back
                src = os.path.join(self.rule_dir, _safe_name(name) + ".json")
                if os.path.exists(src):
                    os.makedirs(os.path.join(self.rule_dir, "deleted"), exist_ok=True)
                    os.replace(src, os.path.join(self.rule_dir, "deleted", os.path.basename(src)))
                return {"ok": True}
        raise vsrv.SolverError("no such rule profile")

    def _write_db(self, db):
        with open(self.db_path + ".tmp", "w") as fh:
            json.dump(db, fh, indent=1)
        os.replace(self.db_path + ".tmp", self.db_path)

    def save_database(self, b):
        db = b.get("database")
        if not isinstance(db, dict):
            raise vsrv.SolverError("database must be an object")
        try:
            for rule in db.get("textures", []):
                sb.texture_matches(rule.get("when", {}), sb.texture("AsKd2c"))
            sb.check_size_rules(db)
        except ValueError as e:
            raise vsrv.SolverError(str(e))
        db["spot"] = _clean_path(db.get("spot"))
        db["flops"] = _clean_path(db.get("flops"))
        self._write_db(db)
        return {"ok": True}

    def flop_files(self):
        out = []
        dirs = [self.flops_dir, os.path.join(os.path.dirname(HERE), "flops")]
        seen = set()
        for d in dirs:
            if d and os.path.isdir(d):
                for fn in sorted(os.listdir(d)):
                    p = os.path.abspath(os.path.join(d, fn))
                    if fn.endswith(".txt") and p not in seen:
                        seen.add(p)
                        out.append(p)
        return out

    def tree_sizes(self):
        """The bet and raise sizes of the database's tree per street (both players, as written in the spot
        file's #Key#Value headers), for the profile editor's menus. Empty when no spot file is set."""
        db = self.database()
        out = {st: {"bet": [], "raise": []} for st in ("flop", "turn", "river")}
        out["error"] = None
        spot = _clean_path(db.get("spot"))
        if not spot:
            out["error"] = "No spot file is set in the Database card."
            return out
        path = os.path.join(self.ws, spot)
        try:
            with open(path) as fh:
                cfg = sb.simplify.tb.parse_config(fh.read())
        except OSError:
            out["error"] = f"Spot file not found: {path}"
            return out
        except ValueError as e:
            out["error"] = f"Couldn't read the tree in {path}: {e}"
            return out
        def order(xs):
            xs = list(dict.fromkeys(x for x in xs if x))
            num = sorted((x for x in xs if x.replace(".", "", 1).isdigit()), key=float)
            return num + [x for x in xs if x not in num]

        for i, street in enumerate(("flop", "turn", "river")):
            bets, raises = [], []
            per = {}
            for player in (0, 1):
                sc = cfg.street(i, player)
                pb = ["a" if s.kind == "allin" else s.text for s in list(sc.bet) + list(sc.donk)]
                pr = ["a" if s.kind == "allin" else s.text for s in sc.raise_]
                if sc.add_allin or sc.cap_allin:
                    pb.append("a")
                    pr.append("a")
                bets += pb
                raises += pr
                side = ("OOP", "IP")[player]
                per[f"bet_{side}"], per[f"raise_{side}"] = order(pb), order(pr)
            # both players' sizes, and each position's own (bet_IP, raise_OOP...)
            out[street] = {"bet": order(bets), "raise": order(raises), **per}
        try:  # every bet/raise line each position has in this tree, for the Line menu
            out["lines"] = sb.tree_lines(cfg)
        except Exception as e:  # noqa: BLE001 - the menus still work from the sizes alone
            out["lines"] = None
            out["lines_error"] = str(e)
        if not any(out[st]["bet"] for st in ("flop", "turn", "river")):
            out["error"] = f"No #Key#Value bet sizes (e.g. #FlopConfig.BetSize#33,75) in {path}"
        return out

    def spot_files(self, _b=None):
        """Spot files near the workspace and the package (and the usual OpenSolverBench folders), for the
        Spot file menu: .txt/.cfg files whose first few KB hold a #...Config.BetSize# tree line."""
        home = os.path.expanduser("~")
        roots = [self.ws, os.path.dirname(os.path.dirname(HERE)), os.path.dirname(HERE),
                 os.path.join(home, "Documents", "OpenSolverBench"),
                 os.path.join(home, "OneDrive", "Documents", "OpenSolverBench"),
                 os.path.join(home, "OneDrive", "Documents", "Custom Solver")]
        found, seen, budget = [], set(), [4000]
        skip = {"node_modules", ".git", "__pycache__", "results", "flops", "static"}

        def walk(d, depth):
            try:
                entries = sorted(os.scandir(d), key=lambda e: e.name.lower())
            except OSError:
                return
            for e in entries:
                budget[0] -= 1
                if budget[0] < 0 or len(found) >= 60:
                    return
                if e.is_dir(follow_symlinks=False):
                    if depth < 4 and e.name not in skip and not e.name.startswith("."):
                        walk(e.path, depth + 1)
                elif e.name.lower().endswith((".txt", ".cfg")):
                    p = os.path.abspath(e.path)
                    if p in seen:
                        continue
                    seen.add(p)
                    try:
                        if e.stat().st_size > 400_000:
                            continue
                        with open(p, errors="replace") as fh:
                            head = fh.read(8192)
                    except OSError:
                        continue
                    if "Config.BetSize#" in head or "ConfigIP.BetSize#" in head:
                        found.append(p)
        for r in roots:
            if r and os.path.isdir(r):
                walk(r, 0)
        return {"files": found}

    def plan(self, _b=None):
        db = self.database()
        try:
            flops = sb.parse_flops(db["flops"], self.ws) if db.get("flops") else []
        except (OSError, ValueError) as e:
            raise vsrv.SolverError(f"flops: {e}")
        names = {p["name"] for p in self.profiles()} | {"full"}
        rows = []
        for flop, w in flops:
            picks = sb.pick_profiles(db, flop)
            tex = sb.texture(flop)
            rows.append({"flop": flop, "weight": w, "texture": {k: tex[k] for k in
                         ("suits", "paired", "high", "broadways", "connected")},
                         "profiles": picks, "missing": [n for n in picks.values() if n not in names],
                         "sizes": {s: [p for p in (sb.apply_size_rules(db, flop, s, None) or {"name": "full + all sizes"})
                                       ["name"].split(" + ", 1)[-1].split(", ")] for s in picks}})
        return {"flops": rows}

    # ---- running
    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def run(self, b):
        with self.mu:
            if self.running():
                raise vsrv.SolverError("a database run is already going")
            if not os.path.exists(self.db_path):
                raise vsrv.SolverError("save the database first")
            missing = sorted({n for r in self.plan()["flops"] for n in r["missing"]})
            if missing:
                raise vsrv.SolverError("no profile named " + ", ".join(missing))
            cmd = [sys.executable, os.path.join(TOOLS, "simplify_batch.py"), "run", self.db_path,
                   "--solver", self.solver_exe]
            if b.get("only"):
                cmd += ["--only", str(b["only"])]
            self.log.clear()
            self.last_rc = None
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         bufsize=1, cwd=self.ws)
            threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
        return {"ok": True}

    def _pump(self, proc):
        for line in proc.stdout:
            self.log.append(line.rstrip())
        self.last_rc = proc.wait()

    def stop(self, _b=None):
        if self.running():
            self.proc.terminate()
        return {"ok": True}

    def summary(self):
        db = self.database()
        path = os.path.join(self.ws, db.get("out", "results"), "summary.csv")
        if not os.path.exists(path):
            return []
        with open(path, newline="") as fh:
            return list(csv.DictReader(fh))

    def result_trees(self, side: str) -> list[dict]:
        """Saved trees of the database run for one side ("IP", "OOP" or "full"), one per flop.
        A side its rules left unsimplified has no tree of its own: that flop's full tree stands in."""
        db = self.database()
        out = os.path.join(self.ws, db.get("out", "results"))
        weights = {}
        try:
            weights = {f: w for f, w in sb.parse_flops(db["flops"], self.ws)} if db.get("flops") else {}
        except (OSError, ValueError):
            pass
        rows = []
        if not os.path.isdir(out):
            return rows
        for flop in sorted(os.listdir(out)):
            folder = os.path.join(out, flop)
            if len(flop) != 6 or not os.path.isdir(folder):
                continue
            for tag in ([side, "full"] if side != "full" else ["full"]):
                path = os.path.join(folder, f"{tag}.cfr")
                if os.path.isfile(path):
                    w = weights.get(flop)
                    rows.append({"flop": flop, "path": path, "tree": tag, "weight": w if w and w > 0 else 1.0})
                    break
        return rows

    def results(self, _b=None):
        return {"out": os.path.join(self.ws, self.database().get("out", "results")),
                "sides": {side: len(self.result_trees(side)) for side in ("IP", "OOP", "full")}}

    def state(self):
        return {"workspace": self.ws, "profiles": self.profiles(), "database": self.database(),
                "flop_files": self.flop_files(), "running": self.running(), "last_rc": self.last_rc,
                "log": list(self.log)[-80:], "summary": self.summary(), "tree_sizes": self.tree_sizes(),
                "rule_profiles": self.rule_profiles(),
                "line_defs": sb.line_defs_json()}

    # ---- HTTP
    def api(self, method, path, query, body):
        sub = path[len("/api/simplify"):]
        if sub == "/state":
            return 200, self.state()
        if sub == "/results":
            return 200, self.results()
        if method != "POST":
            raise vsrv.SolverError("POST required")
        b = vsrv.need_body(body) if body else {}
        ops = {"/profile": self.save_profile, "/profile_delete": self.delete_profile,
               "/database": self.save_database, "/rule_profile": self.save_rule_profile, "/rule_profile_delete": self.delete_rule_profile, "/spots": self.spot_files, "/plan": self.plan, "/run": self.run, "/stop": self.stop}
        if sub in ops:
            return 200, ops[sub](b)
        return 404, {"error": "unknown endpoint"}
