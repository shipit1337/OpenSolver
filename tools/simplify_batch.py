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
    low_gap_min  the two cards under the top card are at least this many ranks apart (A93: 6, A64: 2):
                 4 keeps dry boards like A93 / A72 / A83 and drops A64 / A76 / A87
    low_gap_max  at most this many apart (A64, A87: 1-2)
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
import re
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
        "low_gap": ranks[1] - ranks[2],  # the two cards under the top card: 9-3 = 6, 6-4 = 2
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
        elif k == "low_gap_min":
            if tex["low_gap"] < int(v):
                return False
        elif k == "low_gap_max":
            if tex["low_gap"] > int(v):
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


# ----- sizes by position and line -------------------------------------------------------------------------------
#
# The Simplify view's texture rules can also name a position (IP / OOP) and an action line, in the line
# notation of the trainer docs (hyphens separate streets; the last segment is the decision), and map each
# texture to one size for that decision. They live in the database as
#     "size_rules": {"IP|B": {"rules": [{"when": {...}, "size": "33"}, ...], "default": "75"}, ...}
# ("default" "" or missing: flops no rule matches keep the side's profile there). For each flop and side
# the first matching rule's size is written into that side's profile as a fixed size for the line
# (tools/simplify.py "line_sizes" / "raise_sizes"), on top of whatever the profile does elsewhere.

# line -> (street, "bet" or "raise", line_sizes entry or facing level, positions, description)
LINE_DEFS = {
    "B":       ("flop", "bet", {"line": "any"}, ("IP", "OOP"), "Flop bet (IP when checked to; OOP lead)"),
    "XR":      ("flop", "raise", "1", ("OOP",), "Flop check-raise"),
    "R":       ("flop", "raise", "1", ("IP",), "Flop raise vs a lead"),
    "BF":      ("flop", "raise", "2", ("IP", "OOP"), "Flop bet, facing a raise: re-raise (3-bet)"),
    "XRF":     ("flop", "raise", "3", ("OOP",), "Flop check-raise, facing a re-raise: 4-bet"),
    "RF":      ("flop", "raise", "3", ("IP",), "Flop raise, facing a re-raise: 4-bet"),
    "B-B":     ("turn", "bet", {"line": "aggressor", "bets": 1}, ("IP", "OOP"), "Turn bet after a flop bet was called"),
    "XR-B":    ("turn", "bet", {"line": "aggressor", "bets": 2}, ("OOP",), "Turn bet after a flop check-raise was called"),
    "R-B":     ("turn", "bet", {"line": "aggressor", "bets": 2}, ("IP",), "Turn bet after a flop raise was called"),
    "X-B":     ("turn", "bet", {"line": "checked"}, ("IP", "OOP"), "Turn bet after the flop checked through (OOP: probe)"),
    "XC-B":    ("turn", "bet", {"line": "caller", "bets": 1}, ("OOP",), "Turn donk after check-calling the flop"),
    "C-B":     ("turn", "bet", {"line": "caller", "bets": 1}, ("IP",), "Turn bet after calling a flop lead"),
    "…-XR":    ("turn", "raise", "1", ("OOP",), "Turn check-raise"),
    "…-R":     ("turn", "raise", "1", ("IP",), "Turn raise vs a bet"),
    "…-BF":    ("turn", "raise", "2", ("IP", "OOP"), "Turn bet, facing a raise: re-raise"),
    "…-B-B":   ("river", "bet", {"line": "aggressor", "bets": 1}, ("IP", "OOP"), "River bet after a turn bet was called"),
    "…-XR-B":  ("river", "bet", {"line": "aggressor", "bets": 2}, ("OOP",), "River bet after a turn check-raise was called"),
    "…-R-B":   ("river", "bet", {"line": "aggressor", "bets": 2}, ("IP",), "River bet after a turn raise was called"),
    "…-X-B":   ("river", "bet", {"line": "checked"}, ("IP", "OOP"), "River bet after the turn checked through"),
    "…-XC-B":  ("river", "bet", {"line": "caller", "bets": 1}, ("OOP",), "River donk after check-calling the turn"),
    "…-C-B":   ("river", "bet", {"line": "caller", "bets": 1}, ("IP",), "River bet after calling a turn lead"),
    "…-…-XR":  ("river", "raise", "1", ("OOP",), "River check-raise"),
    "…-…-R":   ("river", "raise", "1", ("IP",), "River raise vs a bet"),
    "…-…-BF":  ("river", "raise", "2", ("IP", "OOP"), "River bet, facing a raise: re-raise"),
}


PATH_RE = re.compile(r"^[XBCR]+(-[XBCR]+){0,2}$")
STREET_NAMES = ("flop", "turn", "river")


def path_kind(path: str) -> tuple[str, str]:
    """(street, "bet"/"raise") of a full line like "B-X-B" (a flop-rooted tree: one code per street)."""
    parts = path.split("-")
    return STREET_NAMES[len(parts) - 1], ("raise" if parts[-1].endswith("R") else "bet")


def tree_lines(cfg) -> dict[str, list[dict]]:
    """Every bet and raise decision line each position has in the tree `cfg` describes, in the trainer docs'
    notation (simplify.node_path): walks the tree builder's action tree, no cards. OOP turn/river leads after
    calling (donk bets) are listed even where the tree has none, marked "adds": a size there adds them."""
    tb = simplify.tb
    found = {0: set(), 1: set()}
    leads = set()

    def walk(node, codes, pending):
        """codes[player]: that player's code per street so far (the last one is the current street);
        pending: a bet or raise is waiting for an answer on this street."""
        me = node.to_act
        kids = tb._children(cfg, node)
        if any(aggr for _, _, aggr in kids):  # a bet/raise decision: record its line
            found[me].add("-".join(codes[me][:-1] + [codes[me][-1] + ("R" if pending else "B")]))
        for _, nxt, aggr in kids:
            if nxt is None:
                continue
            sym = ("R" if pending else "B") if aggr else ("C" if pending else "X")
            c = [list(codes[0]), list(codes[1])]
            c[me][-1] += sym
            if nxt.street != node.street:  # the street closed: a new code for each player
                if c[0][-1].endswith("C"):  # OOP called it: a lead next street is a donk line
                    leads.add("-".join(c[0] + ["B"]))
                c[0].append("")
                c[1].append("")
                walk(nxt, c, False)
            else:
                walk(nxt, c, aggr)

    root = tb.Node(0, (0, 0), tb.OOP, False, None, removed=tuple(cfg.removed_lines), extra=tuple(cfg.extra_lines))
    walk(root, [[""], [""]], False)
    out = {}
    for player, pos in ((0, "OOP"), (1, "IP")):
        lines = set(found[player]) | (leads if player == 0 else set())
        rows = []
        for p in lines:
            if not PATH_RE.match(p):
                continue
            street, kind = path_kind(p)
            rows.append({"line": p, "street": street, "kind": kind,
                         "adds": player == 0 and p in leads and p not in found[0]})
        rows.sort(key=lambda r: (STREET_NAMES.index(r["street"]), r["kind"] == "raise", len(r["line"]), r["line"]))
        out[pos] = rows
    return out


def line_defs_json() -> list[dict]:
    """LINE_DEFS for the viewer's Line menu."""
    return [{"line": k, "street": v[0], "kind": v[1], "positions": list(v[3]), "label": v[4]}
            for k, v in LINE_DEFS.items()]


def _has_facing(when) -> bool:
    return any("facing" in g for g in (when if isinstance(when, list) else [when or {}]))


def card_lines(line: str) -> bool:
    """A full turn or river line: its rules test the street's new card (simplify.CARD_CONDS), not the flop."""
    return bool(PATH_RE.match(line)) and path_kind(line)[0] != "flop"


def line_entries(db: dict, flop: str, side: str) -> list[tuple[str, dict, str]]:
    """(line, entry, shown) for every line of `side` that a size rule settles on this flop.

    Flop lines (and the older fixed line names): the first rule whose flop texture matches gives the size,
    else the line's "or else" size. Turn and river lines: the rules travel with the line and are tested on
    each runout's new card in the solve ("card_rules"); "or else" covers the cards no rule takes ("" leaves
    those to the default size). An entry is {"size", "force"?, "card_rules"?}; "force" is a range bet."""
    tex = texture(flop)
    out = []
    for key, block in (db.get("size_rules") or {}).items():
        pos, _, line = key.partition("|")
        if pos.upper() != side.upper() or line_kind(line, side) is None:
            continue
        kind = line_kind(line, side)[1]
        rb = lambda size, flag: bool(flag) and kind == "bet" and size.lower() not in ("x", "all", "")
        default = str(block.get("default") or "").replace(" ", "")
        if card_lines(line):
            rules = [{"when": r.get("when", {}), "size": str(r["size"]).replace(" ", ""),
                      **({"force": True} if rb(str(r["size"]), r.get("rangebet")) else {})}
                     for r in block.get("rules", []) if r.get("size")]
            if not rules and not default:
                continue
            entry = {"size": default, **({"force": True} if rb(default, block.get("default_rangebet")) else {})}
            if rules:
                entry["card_rules"] = rules
            shown = (f"{len(rules)} card rule{'s' if len(rules) != 1 else ''}, else " if rules else "") + \
                (default or "default") + (" rangebet" if entry.get("force") else "")
            out.append((line, entry, shown))
            continue
        if kind == "raise" and any(_has_facing(r.get("when", {})) for r in block.get("rules", [])):
            # "facing" depends on the node, not the flop: the flop part is settled here, the rules that still
            # need the faced size travel to the solve (in order; the first rule with no facing part ends it)
            node_rules, size = [], default
            for r in block.get("rules", []):
                if not r.get("size"):
                    continue
                left = []
                for g in (r.get("when") if isinstance(r.get("when"), list) else [r.get("when") or {}]):
                    if texture_matches({k: v for k, v in g.items() if k != "facing"}, tex):
                        left.append({"facing": g["facing"]} if "facing" in g else None)
                if None in left:  # a row with no facing part matched this flop: every node takes this size
                    size = str(r["size"]).replace(" ", "")
                    break
                if left:
                    node_rules.append({"when": left if len(left) > 1 else left[0],
                                       "size": str(r["size"]).replace(" ", "")})
            if not node_rules and not size:
                continue
            entry = {"size": size or ""}
            if node_rules:
                entry["card_rules"] = node_rules
            out.append((line, entry, (f"{len(node_rules)} facing rule{'s' if len(node_rules) != 1 else ''}, else "
                                      if node_rules else "") + (size or "all sizes")))
            continue
        hit = next((r for r in block.get("rules", [])
                    if r.get("size") and texture_matches(r.get("when", {}), tex)), None)
        if hit is None and default:
            hit = {"size": default, "rangebet": block.get("default_rangebet", False)}
        if hit:
            size = str(hit["size"]).replace(" ", "")
            entry = {"size": size, **({"force": True} if rb(size, hit.get("rangebet")) else {})}
            out.append((line, entry, size + (" rangebet" if entry.get("force") else "")))
    return out


def size_rule_picks(db: dict, flop: str, side: str) -> list[tuple[str, str]]:
    """(line, what it gets) for every line of `side` a size rule settles on this flop, for the plan."""
    return [(line, shown) for line, _, shown in line_entries(db, flop, side)]


def line_kind(line: str, side: str) -> tuple[str, str] | None:
    """(street, "bet"/"raise") for a line key: a full line ("XC-XR") or an older LINE_DEFS name; None if
    it's neither (or the old name isn't one of that position's lines)."""
    if PATH_RE.match(line):
        return path_kind(line)
    if line in LINE_DEFS and side.upper() in LINE_DEFS[line][3]:
        return LINE_DEFS[line][:2]
    return None


def method(db: dict, side: str) -> str:
    """How `side` is simplified: "protocol" (the line rules and the default bet size) or "best" (every
    decision gets the tree size with the best EV; the flop and turn rules and the default size aren't used)."""
    return "best" if (db.get("method") or {}).get(side.upper()) == "best" else "protocol"


def river_default(db: dict, side: str) -> str:
    """The side's river default: "best" (the best of its sizing schemes by EV, the default), "same" (the
    default bet size), "all" (the tree's sizes) or a scheme ("27,150"). The older "default_rivers":
    {"IP": false} means "all"; "" (an earlier "same as default") means "same"."""
    side = side.upper()
    dr = db.get("default_river") or {}
    if side not in dr:
        return "all" if (db.get("default_rivers") or {}).get(side, True) is False else "best"
    return str(dr[side] or "same")


def schemes_for(db: dict, side: str) -> list[str]:
    """The sizing schemes `side` may use (each scheme's IP / OOP boxes), as "27,150" strings."""
    out = []
    for sc in db.get("schemes") or []:
        v = ",".join(str(z) for z in sc.get("sizes") or [])
        if v and sc.get(side.upper(), True) is not False and v not in out:
            out.append(v)
    return out


def default_size(db: dict, side: str, street: str = "") -> str:
    """The side's default size on `street` ("" = none: the tree's sizes, or a search): db "default_size":
    {"IP": "45"}. On the river the river default decides: a scheme gives its sizes, "same" the default bet
    size, "all" and "best" nothing here."""
    side = side.upper()
    if street == "river":
        dr = river_default(db, side)
        if dr in ("all", "best"):
            return ""
        if dr != "same":
            return dr
    return str((db.get("default_size") or {}).get(side) or "")


def apply_size_rules(db: dict, flop: str, side: str, prof: dict | None) -> dict | None:
    """`prof` (None: the full tree) with this flop's simplification for `side` written in; unchanged when
    nothing applies. Protocols: the line rules, the default bet size, the river default. Find the best size:
    every flop and turn decision (bets and raises) searched over the tree's sizes, the river by its default
    (river line rules still apply in both)."""
    best = method(db, side) == "best"
    entries = line_entries(db, flop, side)
    if best:  # only the river lines' rules (the sizing schemes) run with the search
        entries = [e for e in entries if line_kind(e[0], side)[0] == "river"]
    dr, schemes = river_default(db, side), schemes_for(db, side)
    defaults = {street: ("" if best else default_size(db, side, street)) for street in ("flop", "turn", "river")}
    if best and dr not in ("all", "best", "same"):
        defaults["river"] = dr  # a fixed scheme as the river default
    river_search = (dr == "best" and schemes) or (best and (dr == "same" or (dr == "best" and not schemes)))
    if not entries and not any(defaults.values()) and not best and not river_search:
        return prof
    out = json.loads(json.dumps(prof)) if prof else {"name": "full", "streets": {}}
    streets = out.setdefault("streets", {})
    shown = []
    if best:
        for street in ("flop", "turn"):
            streets[street] = {"mode": "auto", "sizes": "tree"}
        shown.append("best size (EV) flop + turn")
    if river_search:
        if dr == "best" and schemes:
            streets["river"] = {"mode": "schemes", "schemes": [s.replace(",", " ") for s in schemes]}
            shown.append("river best of " + " | ".join(schemes))
        else:
            streets["river"] = {"mode": "auto", "sizes": "tree"}
            shown.append("river best size (EV)")
        if not best:  # protocols: raises no rule sets keep every size (no search)
            streets["river"]["raises"] = {"mode": "full"}
    shown += [f"{line} {s}" for line, _, s in entries]
    for street, d in defaults.items():  # every bet no line rule settles bets this size (full-tree streets)
        st = streets.setdefault(street, {"mode": "full"})
        if d and st.get("mode", "full") == "full":
            st["default_size"] = d
    if any(defaults.values()):
        ds = defaults["flop"] or defaults["turn"]
        river = defaults["river"] or ("search" if river_search else "all sizes")
        shown.append((f"default {ds}" if ds else "") + (f", river {river}" if defaults["river"] != ds and
                                                       not river_search else ""))
    elif not best and not river_search:
        pass
    elif dr == "all" or (dr == "best" and not schemes and not best):
        shown.append("river all sizes")
    for line, entry, _ in entries:
        street, kind = line_kind(line, side)
        st = streets.setdefault(street, {"mode": "full"})
        if PATH_RE.match(line):  # a full line: matched exactly
            if kind == "bet":
                st.setdefault("line_sizes", []).append(dict(path=line, **entry))
            elif entry.get("card_rules"):
                st.setdefault("raise_paths", {})[line] = entry
            elif entry["size"].lower() != "all":
                st.setdefault("raise_paths", {})[line] = entry["size"]
            continue
        arg = LINE_DEFS[line][2]
        if kind == "bet":
            st.setdefault("line_sizes", []).append(dict(arg, **entry))
        else:
            st.setdefault("raise_sizes", {})[arg] = entry["size"]
    out["name"] = (prof or {}).get("name", "full") + " + " + ", ".join(s.strip(", ") for s in shown if s.strip(", "))
    return out


def check_size_rules(db: dict) -> None:
    for name in ("default_size", "default_river", "method"):
        for side in (db.get(name) or {}):
            if side.upper() not in SIDES:
                raise ValueError(f"{name}: unknown position {side!r}")
    for key, block in (db.get("size_rules") or {}).items():
        pos, _, line = key.partition("|")
        if pos.upper() not in SIDES or not (PATH_RE.match(line) or line in LINE_DEFS):
            raise ValueError(f"size rules: unknown position or line {key!r}")
        for r in block.get("rules", []):
            if card_lines(line):  # an unknown condition raises now
                simplify.card_conditions_match(r.get("when", {}), ["As", "Kd", "2c", "3h"])
            else:
                w = r.get("when", {})
                texture_matches([{k: v for k, v in g.items() if k != "facing"}
                                 for g in (w if isinstance(w, list) else [w or {}])], texture("AsKd2c"))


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
    check_size_rules(db)
    return db, base, flops, profiles


def cmd_plan(args) -> int:
    db, base, flops, profiles = load_db(args.database)
    missing = set()
    for flop, w in flops:
        picks = pick_profiles(db, flop)
        missing |= {n for n in picks.values() if n not in profiles}
        tex = texture(flop)
        print(f"{flop:8s} {tex['suits']:9s} {'paired ' if tex['paired'] else '       '}"
              + "  ".join(f"{s}: {n}" + "".join(f", {l} {z}" for l, z in size_rule_picks(db, flop, s))
                          for s, n in picks.items()))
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
            prof = apply_size_rules(db, flop, side, profiles.get(name)) if side != "full" else None
            if prof is not None:
                name = prof.get("name", name)
            if side != "full" and prof is None and os.path.exists(os.path.join(d, "full.json")):
                # an unsimplified side is the full solve: reuse it instead of solving again
                with open(os.path.join(d, "full.json")) as fh:
                    res = json.load(fh)
                res["profile"] = "full"
                with open(os.path.join(d, f"{tag}.json"), "w") as fh:
                    json.dump(res, fh, indent=1)
                continue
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
