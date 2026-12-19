#!/usr/bin/env python3
"""Simplified solves over a flop database: flop-texture rules pick a protocol profile per flop and side,
and every flop is solved and saved without further input.

Usage:
    python3 tools/simplify_batch.py run DATABASE.json [--solver PATH] [--only Ks7d2c,...] [-v]
    python3 tools/simplify_batch.py plan DATABASE.json          # which profile each flop gets, no solving
    python3 tools/simplify_batch.py profiles DIR                # list the profiles in a folder, checked
    python3 tools/simplify_batch.py import PROFILE.json DIR     # copy a profile into a folder (checked)

A *protocol profile* is one side's simplification settings, saved as a JSON file so it can be reused on
any tree and shared:
    {"name": "BTN SRP standard",
     "streets": {                                    # the "streets" of a tools/simplify.py spec
        "flop":  {"mode": "protocol", "profile_data": {"default": "33"}, "force_bet": true},
        "turn":  {"mode": "protocol", "profile_data": {"default": "100", "rules": [
                     {"when": "board_pairs", "size": "50"}, {"when": "overcard", "size": "50"}]}},
        "river": {"mode": "schemes", "schemes": ["50", "75"]}}}
The rules inside a street are in priority order (first match wins). A profile named "full" (no file
needed) leaves that side unsimplified.

A *database* file names the tree, the flops, the texture rules and where results go:
    {"spot": "srp_str_vs_btn.txt",     # ranges, pot, stacks and the #Key#Value tree (its board is replaced)
     "flops": "flops/wsolver_81.txt",  # or a list ["Ks7d2c", ...]; "flop:weight" lines are fine
     "profiles_dir": "profiles",
     "sides": ["IP", "OOP"],           # a simplified solve per side (the other side plays the full tree)
     "full": true,                     # also a full solve per flop (the EV baseline)
     "textures": [                     # first match wins; each "when" holds conditions that must all be true
        {"when": {"suits": "monotone"}, "profiles": {"IP": "BTN monotone", "OOP": "Straddle monotone"}},
        {"when": {"paired": true},      "profiles": {"IP": "BTN paired"}},
        {"when": {"high": "A"},         "profiles": {"IP": "BTN A-high"}}],
     "default_profiles": {"IP": "BTN SRP standard", "OOP": "Straddle SRP standard"},
     "out": "results/srp_str_vs_btn",
     "settings": {"search_accuracy": 1.0, "accuracy": 0.3, "threads": 0, "algorithm": "v4_hybrid",
                  "info_freq": "auto", "after_build": ["set_rake 0.05 40"],
                  "save": "no_rivers"}}             # or "full" (every street; large) or false
A side a matching rule doesn't name falls through to the next rule, then to default_profiles.

A rule's "when" is a condition object (every condition in it must hold: AND) or a list of objects (any one
of them: OR); objects can also hold "any": [...] / "all": [...] / "not": {...} to nest. Examples:
    {"broadways": 2, "suits": "two_tone"}                       double broadway AND two-tone
    [{"high": "K"}, {"high": "Q", "suits": "rainbow"}]          K-high, OR Q-high AND rainbow
    {"high": ["K", "Q"], "suits": "rainbow"}                    (K-high OR Q-high) AND rainbow

Texture conditions (all optional; any value can be a list meaning "one of these"):
    suits        "rainbow" | "two_tone" | "monotone"
    paired       true / false (any pair on the flop, trips included)
    trips        true / false
    high         the top card's rank, e.g. "A" or ["K", "Q"]
    high_min / high_max   the top card at least / at most this rank ("T")
    low_max      every card at most this rank ("9": a low board)
    broadways    how many cards are T or higher (0-3); 2 is "double broadway"
    broadways_min   at least this many
    connected    true: three ranks within a five-card window (a straight possible with two cards);
                 false: not
    gutters      how many distinct straights two hole cards can make on the flop (0 for K72)
    has          the flop holds a card of this rank (or one of these ranks), e.g. "A" or ["A", "K"]
    not          a condition object that must NOT hold

Results: out/<flop>/{full,IP,OOP}.json (the tools/simplify.py result, plus the profile used) and .cfr
saves next to them (dump_tree in the "save" mode, no_rivers by default); out/summary.csv has one row per flop with the EVs and each side's EV cost
against the full solve. A flop whose results exist is skipped, so a stopped run picks up where it was.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simplify  # noqa: E402

RANKS = "23456789TJQKA"
SIDES = ("OOP", "IP")


# ----- flops and textures -------------------------------------------------------------------------------------

def parse_flops(src, base: str) -> list[tuple[str, float | None]]:
    if isinstance(src, str):
        path = os.path.join(base, src)
        with open(path) as fh:
            text = fh.read()
        items = [x for line in text.splitlines() for x in line.split(",")]
    else:
        items = list(src)
    out = []
    for it in items:
        it = it.split("#")[0].strip()
        if not it:
            continue
        board, _, w = it.partition(":")
        board = board.strip()
        if len(board) != 6:
            raise ValueError(f"bad flop {board!r}")
        out.append((board[0].upper() + board[1].lower() + board[2].upper() + board[3].lower()
                    + board[4].upper() + board[5].lower(), float(w) if w.strip() else None))
    return out


def _r(c: str) -> int:
    return RANKS.index(c[0].upper())


def texture(flop: str) -> dict:
    cards = [flop[i:i + 2] for i in (0, 2, 4)]
    ranks = sorted((_r(c) for c in cards), reverse=True)
    nsuits = len({c[1].lower() for c in cards})
    distinct = sorted(set(ranks))
    # straights two hole cards can complete: five-rank windows (wheel included) holding 3 distinct board ranks
    windows = [set(range(lo, lo + 5)) for lo in range(0, 9)] + [{12, 0, 1, 2, 3}]
    straights = sum(1 for w in windows if len(w & set(distinct)) == 3)
    return {
        "suits": {1: "monotone", 2: "two_tone", 3: "rainbow"}[nsuits],
        "paired": len(distinct) < 3,
        "trips": len(distinct) == 1,
        "high": RANKS[ranks[0]],
        "high_rank": ranks[0],
        "broadways": sum(r >= RANKS.index("T") for r in ranks),
        "connected": straights > 0,
        "gutters": straights,
        "ranks": [RANKS[r] for r in ranks],
    }


def _one_of(v):
    return v if isinstance(v, list) else [v]


def texture_matches(cond, tex: dict) -> bool:
    """`cond` is a condition object (every key must hold: AND), or a list of them (any one: OR). Inside an
    object, "any": [...] and "all": [...] nest further, so (K-high) OR (Q-high AND rainbow) is
    [{"high": "K"}, {"high": "Q", "suits": "rainbow"}]."""
    if isinstance(cond, list):
        return any(texture_matches(c, tex) for c in cond)
    for k, v in cond.items():
        if k == "not":
            if texture_matches(v, tex):
                return False
        elif k == "any":
            if not any(texture_matches(c, tex) for c in v):
                return False
        elif k == "all":
            if not all(texture_matches(c, tex) for c in v):
                return False
        elif k == "has":  # the flop holds at least one card of these ranks
            if not {str(x).upper() for x in _one_of(v)} & set(tex["ranks"]):
                return False
        elif k == "broadways_min":
            if tex["broadways"] < int(v):
                return False
        elif k in ("suits", "paired", "trips", "connected", "broadways", "gutters"):
            if tex[k] not in _one_of(v):
                return False
        elif k == "high":
            if tex["high"] not in [str(x).upper() for x in _one_of(v)]:
                return False
        elif k == "high_min":
            if tex["high_rank"] < RANKS.index(str(v).upper()):
                return False
        elif k in ("high_max", "low_max"):
            if tex["high_rank"] > RANKS.index(str(v).upper()):
                return False
        else:
            raise ValueError(f"unknown texture condition {k!r}")
    return True


# ----- profiles -----------------------------------------------------------------------------------------------

def check_profile(prof: dict, where: str = "") -> None:
    """Raises ValueError when the profile would not run (a mode, size or rule tools/simplify.py rejects)."""
    if not isinstance(prof.get("streets"), dict):
        raise ValueError(f"{where}: a profile needs \"streets\"")
    for street, st in prof["streets"].items():
        if street not in simplify.STREETS:
            raise ValueError(f"{where}: unknown street {street!r}")
        mode = st.get("mode", "full")
        if mode not in ("full", "auto", "schemes", "protocol"):
            raise ValueError(f"{where}: {street}: unknown mode {mode!r}")
        if mode == "protocol":
            pd = st.get("profile_data")
            if pd is None or "default" not in pd:
                raise ValueError(f"{where}: {street}: a protocol needs profile_data with a default")
            for rule in pd.get("rules", []):
                if "size" not in rule:
                    raise ValueError(f"{where}: {street}: a rule without a size")
                if "when" in rule:  # an unknown kind raises
                    simplify.rule_matches(rule, ["As", "Kd", "2c"], "3h")
                if rule.get("line") not in (None, "aggressor", "caller", "checked"):
                    raise ValueError(f"{where}: {street}: unknown line {rule['line']!r}")
        if mode == "auto" and not st.get("sizes"):
            raise ValueError(f"{where}: {street}: auto needs sizes")
        if mode == "schemes" and not st.get("schemes"):
            raise ValueError(f"{where}: {street}: schemes needs schemes")


def load_profiles(folder: str) -> dict[str, dict]:
    out = {}
    if not os.path.isdir(folder):
        return out
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(folder, fn)) as fh:
            prof = json.load(fh)
        name = prof.get("name") or fn[:-5]
        check_profile(prof, fn)
        if name in out:
            raise ValueError(f"two profiles named {name!r}")
        out[name] = prof
    return out


def pick_profiles(db: dict, flop: str) -> dict[str, str]:
    tex = texture(flop)
    sides = [s.upper() for s in db.get("sides", ["IP", "OOP"])]
    picked = {}
    for rule in db.get("textures", []):
        if texture_matches(rule.get("when", {}), tex):
            for side, name in rule.get("profiles", {}).items():
                picked.setdefault(side.upper(), name)
    for side, name in db.get("default_profiles", {}).items():
        picked.setdefault(side.upper(), name)
    return {s: picked.get(s, "full") for s in sides}


# ----- running ------------------------------------------------------------------------------------------------

def spot_for(spot_text: str, flop: str) -> str:
    lines = [l for l in spot_text.splitlines() if not l.startswith("set_board")]
    return f"set_board {flop}\n" + "\n".join(lines) + "\n"


def run_one(db: dict, base: str, spot_text: str, flop: str, side: str | None, prof: dict | None,
            out_dir: str, exe: str, verbose: bool) -> dict:
    s = dict(db.get("settings", {}))
    save = s.pop("save", "no_rivers")
    if save is True:
        save = "no_rivers"
    spec = dict(s, spot_text=spot_for(spot_text, flop), player=side or "IP",
                streets=(prof or {}).get("streets", {}), _path=os.path.join(base, "x"))
    tag = side or "full"
    if save:
        spec["save"] = os.path.abspath(os.path.join(out_dir, f"{tag}.cfr"))
        spec["save_mode"] = save
    t0 = time.time()
    res = simplify.run(spec, exe, verbose)
    res["wall_seconds"] = round(time.time() - t0, 1)
    res["profile"] = (prof or {}).get("name", "full")
    res["flop"] = flop
    with open(os.path.join(out_dir, f"{tag}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def _ev(res: dict | None, side: str) -> float | None:
    try:
        return float(res["final"][f"EV {side}"])
    except (TypeError, KeyError, ValueError):
        return None


def write_summary(db: dict, base: str, flops) -> str:
    out = os.path.join(base, db["out"])
    sides = [s.upper() for s in db.get("sides", ["IP", "OOP"])]
    rows = []
    for flop, w in flops:
        d = os.path.join(out, flop)
        res = {}
        for tag in ["full"] + sides:
            p = os.path.join(d, f"{tag}.json")
            if os.path.exists(p):
                with open(p) as fh:
                    res[tag] = json.load(fh)
        row = {"flop": flop, "weight": w if w is not None else ""}
        full = res.get("full")
        row["full EV OOP"] = _ev(full, "OOP")
        row["full EV IP"] = _ev(full, "IP")
        for side in sides:
            r = res.get(side)
            row[f"{side} profile"] = r.get("profile") if r else ""
            row[f"{side} EV"] = _ev(r, side)
            row[f"{side} cost"] = (round(row[f"{side} EV"] - _ev(full, side), 3)
                                   if r and full and _ev(full, side) is not None else "")
            row[f"{side} seconds"] = r.get("wall_seconds") if r else ""
        rows.append(row)
    path = os.path.join(out, "summary.csv")
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    return path


def load_db(path: str):
    with open(path) as fh:
        db = json.load(fh)
    base = os.path.dirname(os.path.abspath(path))
    flops = parse_flops(db["flops"], base)
    profiles = load_profiles(os.path.join(base, db.get("profiles_dir", "profiles")))
    profiles["full"] = None
    for rule in db.get("textures", []):
        texture_matches(rule.get("when", {}), texture("AsKd2c"))  # an unknown condition raises now
    return db, base, flops, profiles


def cmd_plan(args) -> int:
    db, base, flops, profiles = load_db(args.database)
    missing = set()
    for flop, w in flops:
        picks = pick_profiles(db, flop)
        missing |= {n for n in picks.values() if n not in profiles}
        tex = texture(flop)
        print(f"{flop:8s} {tex['suits']:9s} {'paired ' if tex['paired'] else '       '}"
              + "  ".join(f"{s}: {n}" for s, n in picks.items()))
    if missing:
        print(f"missing profiles: {', '.join(sorted(missing))}", file=sys.stderr)
        return 1
    return 0


def cmd_run(args) -> int:
    db, base, flops, profiles = load_db(args.database)
    if args.only:
        want = {f.strip() for f in args.only.split(",")}
        flops = [(f, w) for f, w in flops if f in want]
    for flop, _ in flops:
        for side, name in pick_profiles(db, flop).items():
            if name not in profiles:
                raise SystemExit(f"{flop} {side}: no profile named {name!r} in {db.get('profiles_dir', 'profiles')}")
    with open(os.path.join(base, db["spot"])) as fh:
        spot_text = fh.read()
    exe = args.solver
    if os.path.exists(exe):
        exe = os.path.abspath(exe)
    elif os.path.exists(exe + ".exe"):
        exe = os.path.abspath(exe + ".exe")
    out = os.path.join(base, db["out"])
    for i, (flop, _) in enumerate(flops, 1):
        d = os.path.join(out, flop)
        os.makedirs(d, exist_ok=True)
        jobs = ([("full", None)] if db.get("full", True) else []) + list(pick_profiles(db, flop).items())
        for side, name in jobs:
            tag = "full" if side == "full" else side
            if os.path.exists(os.path.join(d, f"{tag}.json")):
                continue
            if side != "full" and name == "full" and os.path.exists(os.path.join(d, "full.json")):
                # an unsimplified side is the full solve: reuse it instead of solving again
                with open(os.path.join(d, "full.json")) as fh:
                    res = json.load(fh)
                res["profile"] = "full"
                with open(os.path.join(d, f"{tag}.json"), "w") as fh:
                    json.dump(res, fh, indent=1)
                continue
            prof = profiles.get(name) if side != "full" else None
            print(f"[{i}/{len(flops)}] {flop} {tag} ({name or 'full'})", file=sys.stderr, flush=True)
            res = run_one(db, base, spot_text, flop, None if side == "full" else side, prof, d, exe, args.verbose)
            print(f"    {res['wall_seconds']} s, " + ", ".join(
                f"{k} {v}" for k, v in res.get("final", {}).items() if k.startswith(("EV", "Expl"))),
                file=sys.stderr, flush=True)
        write_summary(db, base, flops)
    print(write_summary(db, base, flops))
    return 0


def cmd_profiles(args) -> int:
    profs = load_profiles(args.dir)
    for name, p in profs.items():
        modes = ", ".join(f"{k}: {v.get('mode', 'full')}" for k, v in p["streets"].items())
        print(f"{name}  ({modes})")
    return 0


def cmd_import(args) -> int:
    with open(args.profile) as fh:
        prof = json.load(fh)
    check_profile(prof, args.profile)
    os.makedirs(args.dir, exist_ok=True)
    name = prof.get("name") or os.path.splitext(os.path.basename(args.profile))[0]
    existing = load_profiles(args.dir)
    if name in existing:
        raise SystemExit(f"a profile named {name!r} is already in {args.dir}")
    dest = os.path.join(args.dir, "".join(c if c.isalnum() or c in "-_ " else "_" for c in name) + ".json")
    shutil.copyfile(args.profile, dest)
    print(dest)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("database")
    r.add_argument("--solver", default=os.path.join(os.path.dirname(HERE), "solver"))
    r.add_argument("--only", help="comma-separated flops")
    r.add_argument("--verbose", "-v", action="store_true")
    p = sub.add_parser("plan")
    p.add_argument("database")
    l = sub.add_parser("profiles")
    l.add_argument("dir")
    i = sub.add_parser("import")
    i.add_argument("profile")
    i.add_argument("dir")
    args = ap.parse_args(argv)
    return {"run": cmd_run, "plan": cmd_plan, "profiles": cmd_profiles, "import": cmd_import}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
