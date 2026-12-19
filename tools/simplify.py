#!/usr/bin/env python3
"""One-sided bet-size simplification: solve a tree where one player uses a single bet size per decision
(two at most on the river), chosen by EV or by protocol rules, while the other plays the full tree.

The tree is built once with every candidate size of the simplified player, then each street is settled in
order (flop, turn, river). A size is switched off at a node with a large negative incentive on its action
(`set_incentives_node`), which the solver's regret update and best responses honor, so it is never played and
never valued; the other actions solve freely. All phases run in the same solver process on the same tree, so
each one starts from where the last one left off (the warm start), and the final solve continues from the
last search instead of from scratch.

    python3 tools/simplify.py SPEC.json [--solver ./solver] [--verbose]

SPEC.json:
    {
      "spot": "spot.txt",          # set_range / set_board / set_pot / set_eff_stack lines and the
                                   # PioViewer-style #Key#Value sizing header (tools/tree_builder.py)
      "player": "OOP",             # the simplified player; the other keeps every size of the config
      "streets": {                 # per street: "full" (the config's sizes), "auto", "schemes" or "protocol"
        "flop":  {"mode": "auto", "sizes": ["33", "75", "125"]},
        "turn":  {"mode": "protocol", "profile": "turn_protocol.json"},
        "river": {"mode": "schemes", "schemes": ["50", "100", "33 125", "50 a"]}
      },
      "search_accuracy": 1.0,      # % of the pot each search phase solves to
      "tie_margin": 0.25,          # % of the node's pot a candidate must win by to replace an earlier one
      "accuracy": 0.3,             # % of the pot the final solve solves to
      "threads": 0, "algorithm": "", "info_freq": "auto",
      "save": "out.cfr",           # optional: dump_tree of the final solve
      "save_mode": "full"          # or no_rivers / no_turns (smaller; later streets re-solved when browsed)
    }

"auto" picks one size from "sizes" per decision node; "schemes" picks one scheme (one or two sizes, "a" for the
all-in) per node. Both compare the simplified player's EV at the node under each candidate: the sum over its
hands' EVs weighted by reach x compatible opponent combos (the solver's `node_evs`, as calc_ev_pp's EV line), after
a search solve with only that candidate allowed. Isomorphic runouts share one node.
On the turn and river every runout is a node of its own, so the choice can differ card by card.

A protocol rule may also name "line": "aggressor" / "caller" / "checked" (how the previous street went for
the simplified player; a "caller" rule enables OOP leads into the aggressor), "bets": N (bets and raises on
the previous street, e.g. 3 for a 3-bet pot), and the size "x" means check
only. A street's "force_bet": true takes the check away where a size is chosen (a range bet).

A protocol profile picks a size from the street's new card without solving:
    {"default": "75",
     "rules": [                                  # first match wins: the list order is the priority
       {"when": "flush_completes", "size": "33"},
       {"when": "board_pairs", "size": "100"},
       {"when": "card", "ranks": "AK", "size": "50"},
       {"when": "overcard", "size": "50"},
       {"when": "straight_completes", "size": "33"},
       {"when": "broadway_straight_completes", "size": "33"},
       {"when": "connector_straight_completes", "size": "33"}
     ]}
Every rule may set "not": true to invert it.

Bets only: the simplified player's raises keep the config's sizes.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from decimal import Decimal
from itertools import product

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tree_builder as tb  # noqa: E402

END = "END"
STREET_CARDS = {"flop": 3, "turn": 4, "river": 5}
STREETS = ("flop", "turn", "river")
RANKS = "23456789TJQKA"


# ----- the solver over UPI ----------------------------------------------------------------------------------

class UpiError(Exception):
    pass


class Upi:
    def __init__(self, exe: str, verbose: bool = False):
        self.verbose = verbose
        self.proc = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.q: queue.Queue = queue.Queue()
        self.progress: list[str] = []
        self.stops = 0
        self.stopped = threading.Condition()
        threading.Thread(target=self._pump, daemon=True).start()
        self.proc.stdin.write("set_end_string " + END + "\n")
        self.proc.stdin.flush()
        self._read()  # the banner, up to the first END

    def _pump(self):
        out = self.proc.stdout
        for raw in out:
            line = raw.rstrip("\n")
            if line == "SOLVER:":
                block = []
                for raw2 in out:
                    l2 = raw2.rstrip("\n")
                    if l2 == END:
                        break
                    block.append(l2)
                self.progress = block
                if self.verbose:
                    expl = next((b for b in block if b.startswith("Exploitable")), "")
                    print("   ", expl, file=sys.stderr)
                continue
            if line.startswith("SOLVER:"):
                if line.startswith("SOLVER: stopped"):
                    with self.stopped:
                        self.stops += 1
                        self.stopped.notify_all()
                continue
            self.q.put(line)
        self.q.put(None)

    def _read(self) -> str:
        lines = []
        while True:
            line = self.q.get()
            if line is None:
                raise UpiError("solver exited")
            if line == END:
                return "\n".join(lines)
            lines.append(line)

    def cmd(self, line: str) -> str:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self._read()
        if resp.startswith("ERROR"):
            raise UpiError(f"{line[:100]} -> {resp.splitlines()[0]}")
        return resp

    def close(self):
        try:
            self.proc.stdin.write("exit\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()


# ----- nodes --------------------------------------------------------------------------------------------------

class BetNode:
    """A first-bet decision node as `first_bet_nodes` lists it: the acting player's investment after each action."""
    __slots__ = ("id", "player", "board", "inv", "dead", "amounts")

    def __init__(self, line: str, player: int):
        nid, board, money, amounts = line.split("|")
        self.id = nid
        self.player = player
        self.board = board.split()
        oop, ip, dead = (int(x) for x in money.split())
        self.inv = (oop, ip)
        self.dead = dead
        self.amounts = [int(x) for x in amounts.split()]


def first_bet_nodes(upi: Upi, player: int, ncards: int, raises: bool = False) -> list[BetNode]:
    """Every decision node of `player` on the street with `ncards` board cards where nobody has bet yet on
    that street (the player's own first bet: a lead, a c-bet, or a stab after a check), each internal node
    once. One solver command (first_bet_nodes) instead of a show_children per node. With `raises`, the nodes
    where the player faces a bet and has two or more raise sizes instead."""
    text = upi.cmd(f"first_bet_nodes {'OOP' if player == 0 else 'IP'} {ncards}" + (" raises" if raises else ""))
    nodes = [BetNode(l, player) for l in text.splitlines() if l.strip()]
    # only nodes with a bet or raise to choose: OOP facing last street's aggressor with no donk sizes can only check
    return [n for n in nodes if any(a > max(n.inv) for a in n.amounts)]


CHUNK = 2000  # nodes per bulk command


def set_masks(upi: Upi, masks: dict[str, list[float]]):
    items = list(masks.items())
    for i in range(0, len(items), CHUNK):
        upi.cmd("set_incentives_nodes " + " ".join(
            f"{nid} {len(m)} " + " ".join(f"{x:g}" for x in m) for nid, m in items[i:i + CHUNK]))


def prune_masks(upi: Upi, masks: dict[str, list[float]]):
    """List each node's switched-off actions (negative incentives) for the next build_tree to leave out."""
    items = [(nid, m) for nid, m in masks.items() if any(x < 0 for x in m)]
    for i in range(0, len(items), CHUNK):
        upi.cmd("prune_nodes " + " ".join(
            f"{nid} {len(m)} " + " ".join("0" if x < 0 else "1" for x in m) for nid, m in items[i:i + CHUNK]))


def node_scores(upi: Upi, player: int, ids: list[str]) -> dict[str, float]:
    """The player's average EV at each node in chips (reach x compatible opponent mass weighted)."""
    out = {}
    pname = "OOP" if player == 0 else "IP"
    for i in range(0, len(ids), CHUNK):
        part = ids[i:i + CHUNK]
        vals = upi.cmd(f"node_evs {pname} " + " ".join(part)).split()
        out.update(zip(part, (float(v) for v in vals)))
    return out


# ----- sizes --------------------------------------------------------------------------------------------------

def bet_total(cfg: tb.Config, size: str, mine: int, pot: int) -> int:
    """The total a first bet of `size` (a pot percentage or "a") puts in at a node, as the tree builder makes it."""
    stack = cfg.stack
    if size.strip().lower() in ("a", "allin", "all-in"):
        return stack
    total = tb._round(mine + Decimal(size) * Decimal(pot) / 100)
    threshold = cfg.allin_threshold * Decimal(stack) / Decimal(100)
    return stack if Decimal(total) > threshold else min(total, stack)


def scheme_mask(cfg, node: BetNode, scheme: list[str], force: bool = False) -> list[float] | None:
    """Incentives that leave only `scheme`'s bets (and the check) at `node`; None when a size of the scheme
    is not in the tree there (rounded onto another size, or past the stack). The scheme ["x"] leaves only
    the check; `force` takes the check away (a range bet)."""
    p = node.player
    mine = node.inv[p]
    pot = node.dead + node.inv[0] + node.inv[1]
    wanted = {bet_total(cfg, s, mine, pot) for s in scheme if s.strip().lower() != "x"}
    amounts = node.amounts
    if not wanted <= set(amounts):
        return None
    # an incentive past anything the action could win switches it off without swamping the averages:
    # a million chips there made early uniform iterations dominate the average strategy and the reports
    block = -2.0 * (cfg.stack + cfg.pot)
    keep_check = not (force and wanted)
    return [0.0 if ((a <= mine and keep_check) or a in wanted) else block for a in amounts]


def _norm_size(s: str) -> str:
    s = str(s).strip().lower()
    return "allin" if s in ("a", "allin", "all-in") else s


def raise_candidates(cfg, st: dict, street: str, player: int) -> list[str]:
    """The raise sizes to choose one from on `street`: the street spec's "raises" ({"mode": "full"} keeps
    them all, {"sizes": [...]} names them), else every raise size the tree has for the player there (and
    the all-in where the tree adds one)."""
    rs = st.get("raises", {})
    if rs.get("mode") == "full":
        return []
    if rs.get("sizes"):
        return [_norm_size(s) for s in rs["sizes"]]
    sc = cfg.street(STREETS.index(street), player)
    out = [_norm_size(sp.text) for sp in sc.raise_]
    if (sc.add_allin or sc.cap_allin or sc.cap_convert) and "allin" not in out:
        out.append("allin")
    return list(dict.fromkeys(out))


def raise_mask(cfg, node: BetNode, size: str) -> list[float] | None:
    """Incentives that leave only the raise of `size` (plus fold and call) at a node facing a bet; None when
    no raise of the tree there comes from that size. Which size makes which raise comes from the tree
    builder's own rules (min-raise, all-in threshold, merges)."""
    p = node.player
    mine, facing = node.inv[p], node.inv[1 - p]
    tnode = tb.Node(STREETS.index({3: "flop", 4: "turn", 5: "river"}[len(node.board)]), node.inv, p, True, None)
    want = None
    for total, labels in tb._aggressive_options(cfg, tnode):
        if size in {_norm_size(l) for l in labels} and total in node.amounts:
            want = total
            break
    if want is None and size == "allin" and cfg.stack in node.amounts:
        want = cfg.stack
    if want is None:
        return None
    block = -2.0 * (cfg.stack + cfg.pot)
    return [0.0 if (a <= facing or a == want) else block for a in node.amounts]


def parse_scheme(s) -> list[str]:
    if isinstance(s, (list, tuple)):
        return [str(x) for x in s]
    return str(s).replace(",", " ").split()


# ----- protocols ----------------------------------------------------------------------------------------------

def _rank(card: str) -> int:
    return RANKS.index(card[0].upper())


def _straight_windows():
    wins = [set(range(lo, lo + 5)) for lo in range(0, 9)]  # 2-6 .. T-A
    wins.append({12, 0, 1, 2, 3})  # wheel
    return wins


def _straight_possible(ranks: set[int], windows=None, connector=False) -> bool:
    for w in windows or _straight_windows():
        have = w & ranks
        if len(have) >= 3:
            if not connector:
                return True
            missing = sorted(w - ranks)
            if len(missing) <= 1:
                return True
            if len(missing) == 2:
                a, b = missing
                if b - a == 1 or {a, b} == {12, 0}:
                    return True
    return False


def rule_matches(rule: dict, before: list[str], card: str) -> bool:
    kind = rule["when"]
    ranks_before = {_rank(c) for c in before}
    ranks_after = ranks_before | {_rank(card)}
    suits_before = [c[1].lower() for c in before]
    s = card[1].lower()
    if kind == "flush_completes":
        hit = max(suits_before.count(x) for x in "cdhs") < 3 and suits_before.count(s) + 1 >= 3
    elif kind == "board_pairs":
        hit = _rank(card) in ranks_before
    elif kind == "card":
        hit = card[0].upper() in str(rule.get("ranks", "")).upper()
    elif kind == "overcard":
        hit = _rank(card) > max(ranks_before)
    elif kind == "straight_completes":
        hit = not _straight_possible(ranks_before) and _straight_possible(ranks_after)
    elif kind == "broadway_straight_completes":
        bw = [set(range(8, 13))]
        hit = not _straight_possible(ranks_before, bw) and _straight_possible(ranks_after, bw)
    elif kind == "connector_straight_completes":
        hit = (not _straight_possible(ranks_before, connector=True)
               and _straight_possible(ranks_after, connector=True))
    else:
        raise ValueError(f"unknown protocol rule {kind!r}")
    return hit != bool(rule.get("not", False))


def previous_street_line(node_id: str) -> str | None:
    """How the street before the node's went, from the node id's actions: "aggressor" if the node's player
    made the last bet or raise there, "caller" if the opponent did, "checked" if it checked through; None on
    the first street of the tree. Actions alternate OOP, IP on each street."""
    parts = node_id.split(":")[2:]
    streets, cur = [], []
    for t in parts:
        if len(t) == 2 and t[0].upper() in RANKS and t[1].lower() in "cdhs":
            streets.append(cur)
            cur = []
        else:
            cur.append(t)
    if not streets:
        return None
    prev = streets[-1]
    player = len(cur) % 2  # who acts at the node: OOP after an even number of actions on its street
    last = max((i for i, a in enumerate(prev) if a.startswith("b")), default=None)
    if last is None:
        return "checked"
    return "aggressor" if last % 2 == player else "caller"


def previous_street_bets(node_id: str) -> int | None:
    """How many bets and raises the street before the node's had (1: a bet called, 2: raised, 3: 3-bet...)."""
    parts = node_id.split(":")[2:]
    streets, cur = [], []
    for t in parts:
        if len(t) == 2 and t[0].upper() in RANKS and t[1].lower() in "cdhs":
            streets.append(cur)
            cur = []
        else:
            cur.append(t)
    return sum(a.startswith("b") for a in streets[-1]) if streets else None


def protocol_size(profile: dict, board: list[str], node_id: str = "") -> str:
    """The first rule that matches wins, else the default. A rule may also name "line": "aggressor",
    "caller" or "checked" (how the previous street went for this player) and "bets": N (the bets and
    raises on the previous street: 1 a bet called, 2 a raise, 3 a 3-bet), alone or with "when".
    The size "x" means no bet there (check only)."""
    before, card = board[:-1], board[-1]
    line = previous_street_line(node_id) if node_id else None
    nbets = previous_street_bets(node_id) if node_id else None
    for rule in profile.get("rules", []):
        if "line" in rule and rule["line"] != line:
            continue
        if "bets" in rule and int(rule["bets"]) != nbets:
            continue
        if "when" not in rule or rule_matches(rule, before, card):
            return str(rule["size"])
    return str(profile["default"])


# ----- the pipeline -------------------------------------------------------------------------------------------

def solve(upi: Upi, accuracy_pct: float, label: str, verbose: bool):
    t0 = time.time()
    upi.cmd(f"set_accuracy {accuracy_pct / 100} fraction")
    upi.cmd("restart_discount")  # the game changed since the last solve: fresh average, warm regrets
    before = upi.stops
    upi.cmd("go")
    with upi.stopped:
        upi.stopped.wait_for(lambda: upi.stops > before)
    upi.cmd("wait_for_solver")
    expl = next((b for b in upi.progress if b.startswith("Exploitable")), "")
    if verbose:
        print(f"  {label}: {time.time() - t0:.1f} s, {expl}", file=sys.stderr)
    return time.time() - t0


def run(spec: dict, exe: str, verbose: bool = False) -> dict:
    base = os.path.dirname(os.path.abspath(spec.get("_path", ".")))
    if "spot_text" in spec:  # tools/simplify_batch.py passes the spot with its board filled in
        spot_text = spec["spot_text"]
    else:
        with open(os.path.join(base, spec["spot"])) as fh:
            spot_text = fh.read()
    player = {"OOP": 0, "IP": 1}[spec["player"].upper()]
    streets = spec.get("streets", {})
    first_street = None

    # the simplified player's bet sizes: every candidate of every street, so one tree holds all of them
    cfg = tb.parse_config(spot_text)
    setup = [l for l in spot_text.splitlines()
             if l.split()[:1] and l.split()[0] in ("set_range", "set_board", "set_pot", "set_eff_stack")]
    board = next(l.split()[1] for l in setup if l.startswith("set_board"))
    nboard = len(board) // 2
    first_street = {3: "flop", 4: "turn", 5: "river"}[nboard]
    plans = {}
    overrides = {}
    for street in STREETS[STREETS.index(first_street):]:
        st = streets.get(street, {"mode": "full"})
        mode = st.get("mode", "full")
        if mode == "full":
            continue
        if mode == "auto":
            cands = [[str(s)] for s in st["sizes"]]
        elif mode == "schemes":
            cands = [parse_scheme(s) for s in st["schemes"]]
        elif mode == "protocol":
            prof = st.get("profile_data")
            if prof is None:
                with open(os.path.join(base, st["profile"])) as fh:
                    prof = json.load(fh)
            sizes = {str(prof["default"])} | {str(r["size"]) for r in prof.get("rules", [])}
            cands = [[s] for s in sorted(sizes)]
            st = dict(st, profile_data=prof)
        else:
            raise ValueError(f"{street}: unknown mode {mode!r}")
        plans[street] = (mode, cands, st)
        sizes = sorted({s for c in cands for s in c if s.lower() not in ("a", "allin", "x")}, key=float)
        allin = any(s.lower() in ("a", "allin") for c in cands for s in c)
        cname = street.capitalize() + "Config" + ("IP" if player == 1 else "")
        overrides[f"{cname}.BetSize"] = ", ".join(sizes + (["a"] if allin else []))
        if player == 0:  # OOP's leads into the previous aggressor use DonkBetSize when it is set
            # a protocol with a "caller" rule asks for those leads (donk bets) even where the config has none
            donk_rules = mode == "protocol" and any(r.get("line") == "caller" for r in st["profile_data"].get("rules", []))
            overrides[f"{cname}.DonkBetSize"] = overrides[f"{cname}.BetSize"] if (
                donk_rules or tb.parse_config(spot_text).street(STREETS.index(street), 0).donk) else ""

    header = []
    for line in spot_text.splitlines():
        if line.startswith("#") and line.count("#") >= 2:
            key = line.split("#")[1]
            if key in overrides:
                continue
        header.append(line)
    for k, v in overrides.items():
        if v:
            header.append(f"#{k}#{v}")
    text = "\n".join(header) + "\n"
    cfg = tb.parse_config(text)
    start = tb.Node(STREETS.index(first_street), (0, 0), tb.OOP, False, None,
                    removed=tuple(cfg.removed_lines), extra=tuple(cfg.extra_lines))
    lines = tb.build_lines(cfg, start)

    upi = Upi(exe, verbose)
    result = {"player": spec["player"], "choices": {}, "timings": {}}
    try:
        for l in setup:
            upi.cmd(l)
        for l in tb.format_lines(lines):
            upi.cmd(l)
        if spec.get("threads"):
            upi.cmd(f"set_threads {spec['threads']}")
        def build():
            upi.cmd("build_tree")
            for extra in spec.get("after_build", []):  # e.g. "set_rake 0.05 40"
                upi.cmd(extra)
            if spec.get("algorithm"):
                upi.cmd(f"set_algorithm {spec['algorithm']}")
            upi.cmd(f"set_info_freq {spec.get('info_freq', 'auto')}")
            result["tree_memory"] = upi.cmd("estimate_tree").strip()

        build()
        final_masks = {}  # every node's chosen sizes, for pruning the final tree
        search_acc = float(spec.get("search_accuracy", 1.0))

        # street by street: the nodes, a mask per candidate, then the choice; bets first, then raises
        def search_pick(label, nodes, cands, masks, st):
            """Search solves, one per candidate, then each node's best candidate by the player's EV."""
            scores = {nid: [None] * len(cands) for nid in masks}
            for ci, cand in enumerate(cands):
                set_masks(upi, {nid: (ms[ci] if ms[ci] is not None else next(m for m in ms if m is not None))
                                for nid, ms in masks.items() if any(m is not None for m in ms)})
                t = solve(upi, search_acc, f"{label} search {' '.join(cand)}", verbose)
                result["timings"][f"{label} {' '.join(cand)}"] = round(t, 2)
                t0 = time.time()
                have = [nid for nid, ms in masks.items() if ms[ci] is not None]
                for nid, v in node_scores(upi, player, have).items():
                    scores[nid][ci] = v
                result["timings"][f"{label} {' '.join(cand)} scoring"] = round(time.time() - t0, 2)
            pots = {node.id: node.dead + node.inv[0] + node.inv[1] for node in nodes}
            min_gain = float(st.get("min_gain", spec.get("min_gain", 0.1)))
            tie = float(st.get("tie_margin", spec.get("tie_margin", 0.25)))
            picks = {}
            for nid, sc in scores.items():
                # The best EV, but a candidate only replaces the one before it (fewer sizes first, then the
                # spec's order) if it wins by more than the search noise: tie_margin % of the node's pot, or
                # min_gain % more for an extra size (a second size never loses EV at equilibrium, so it has
                # to earn its place). Near-ties then go the same way every run.
                order = sorted((i for i in range(len(cands)) if sc[i] is not None), key=lambda i: (len(cands[i]), i))
                if not order:
                    picks[nid] = None
                    continue
                best = order[0]
                for i in order[1:]:
                    margin = tie + (min_gain if len(cands[i]) > len(cands[best]) else 0.0)
                    if sc[i] > sc[best] + margin / 100 * pots[nid]:
                        best = i
                picks[nid] = best
                if verbose and len(scores) <= 8:
                    print(f"  {nid}: " + ", ".join(f"{' '.join(c)}={sc[i]:.3f}" if sc[i] is not None
                                                  else f"{' '.join(c)}=n/a" for i, c in enumerate(cands)),
                          file=sys.stderr)
            result.setdefault("scores", {})[label] = {
                nid: {" ".join(c): (round(sc[i], 4) if sc[i] is not None else None) for i, c in enumerate(cands)}
                for nid, sc in scores.items()} if len(scores) <= 200 else "too many nodes to list"
            return picks

        def apply(label, nodes, cands, masks, picks):
            final = {}
            for node in nodes:
                i = picks.get(node.id)
                if i is not None and masks[node.id][i] is not None:
                    final[node.id] = masks[node.id][i]
            set_masks(upi, final)
            final_masks.update(final)
            result["choices"][label] = {nid: " ".join(cands[i]) for nid, i in sorted(picks.items()) if i is not None}

        for street in STREETS[STREETS.index(first_street):]:
            if street not in plans:
                continue
            mode, cands, st = plans[street]
            nodes = first_bet_nodes(upi, player, STREET_CARDS[street])
            if verbose:
                print(f"{street}: {len(nodes)} decision nodes, {len(cands)} candidates", file=sys.stderr)
            force = bool(st.get("force_bet"))
            masks = {node.id: [scheme_mask(cfg, node, c, force) for c in cands] for node in nodes}
            # later streets stay on their first candidate during the search (the cheap tree)
            for later in STREETS[STREETS.index(street) + 1:]:
                if later in plans:
                    later_masks = {}
                    for node in first_bet_nodes(upi, player, STREET_CARDS[later]):
                        m = scheme_mask(cfg, node, plans[later][1][0])
                        if m:
                            later_masks[node.id] = m
                    set_masks(upi, later_masks)
            if mode == "protocol":
                prof = st["profile_data"]
                picks = {node.id: cands.index([protocol_size(prof, node.board, node.id)]) for node in nodes}
            else:
                picks = search_pick(street, nodes, cands, masks, st)
            apply(street, nodes, cands, masks, picks)

            # raises: one size per node too (facing a bet with two or more raise sizes), picked the same way
            rcands = raise_candidates(cfg, st, street, player)
            if len(rcands) >= 2:
                rnodes = first_bet_nodes(upi, player, STREET_CARDS[street], raises=True)
                if rnodes:
                    if verbose:
                        print(f"{street} raises: {len(rnodes)} decision nodes, {len(rcands)} candidates",
                              file=sys.stderr)
                    rmasks = {node.id: [raise_mask(cfg, node, c) for c in rcands] for node in rnodes}
                    label = f"{street} raises"
                    apply(label, rnodes, [[c] for c in rcands], rmasks,
                          search_pick(label, rnodes, [[c] for c in rcands], rmasks, st))

        # prune (default): the final tree is built without the switched-off sizes, so they take no memory
        # and no time. The searches' rows don't carry over to the new tree: the final solve starts afresh.
        if spec.get("prune", True) and final_masks:
            t0 = time.time()
            upi.cmd("clear_prune")
            prune_masks(upi, final_masks)
            build()
            pruned = upi.cmd("show_prune").split()
            result["pruned_nodes"] = int(pruned[-1]) if pruned else 0
            result["timings"]["prune"] = round(time.time() - t0, 2)
        t = solve(upi, float(spec.get("accuracy", 0.3)), "final", verbose)
        result["timings"]["final"] = round(t, 2)
        stats = {}
        for b in upi.progress:
            if ":" in b:
                k, v = b.split(":", 1)
                stats[k.strip()] = v.strip()
        result["final"] = stats
        if spec.get("save"):
            upi.cmd(f'dump_tree "{os.path.join(base, spec["save"])}" {spec.get("save_mode", "full")}')
    finally:
        upi.close()
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--solver", default=os.path.join(os.path.dirname(HERE), "solver"))
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--out", help="write the result JSON here (default: stdout)")
    args = ap.parse_args(argv)
    with open(args.spec) as fh:
        spec = json.load(fh)
    spec["_path"] = args.spec
    exe = args.solver
    if os.path.exists(exe):  # Windows' CreateProcess does not look in the current folder for a bare name
        exe = os.path.abspath(exe)
    elif os.path.exists(exe + ".exe"):
        exe = os.path.abspath(exe + ".exe")
    res = run(spec, exe, args.verbose)
    text = json.dumps(res, indent=1)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
