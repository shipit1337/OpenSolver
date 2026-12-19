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
    "textures": [], "default_profiles": {"IP": "full", "OOP": "full"}, "out": "results",
    "settings": {"search_accuracy": 1.0, "accuracy": 0.3, "threads": 0, "algorithm": "",
                 "info_freq": "auto", "after_build": [], "save": "no_rivers"},
}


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
        except ValueError as e:
            raise vsrv.SolverError(str(e))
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
        spot = db.get("spot")
        if not spot:
            return out
        try:
            with open(os.path.join(self.ws, spot)) as fh:
                cfg = sb.simplify.tb.parse_config(fh.read())
        except (OSError, ValueError):
            return out
        for i, street in enumerate(("flop", "turn", "river")):
            bets, raises = [], []
            for player in (0, 1):
                sc = cfg.street(i, player)
                for spec in list(sc.bet) + list(sc.donk):
                    bets.append("a" if spec.kind == "allin" else spec.text)
                for spec in sc.raise_:
                    raises.append("a" if spec.kind == "allin" else spec.text)
                if sc.add_allin or sc.cap_allin:
                    bets.append("a")
                    raises.append("a")

            def order(xs):
                xs = list(dict.fromkeys(x for x in xs if x))
                num = sorted((x for x in xs if x.replace(".", "", 1).isdigit()), key=float)
                return num + [x for x in xs if x not in num]
            out[street] = {"bet": order(bets), "raise": order(raises)}
        return out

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
                         "profiles": picks, "missing": [n for n in picks.values() if n not in names]})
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

    def state(self):
        return {"workspace": self.ws, "profiles": self.profiles(), "database": self.database(),
                "flop_files": self.flop_files(), "running": self.running(), "last_rc": self.last_rc,
                "log": list(self.log)[-80:], "summary": self.summary(), "tree_sizes": self.tree_sizes()}

    # ---- HTTP
    def api(self, method, path, query, body):
        sub = path[len("/api/simplify"):]
        if sub == "/state":
            return 200, self.state()
        if method != "POST":
            raise vsrv.SolverError("POST required")
        b = vsrv.need_body(body) if body else {}
        ops = {"/profile": self.save_profile, "/profile_delete": self.delete_profile,
               "/database": self.save_database, "/plan": self.plan, "/run": self.run, "/stop": self.stop}
        if sub in ops:
            return 200, ops[sub](b)
        return 404, {"error": "unknown endpoint"}
