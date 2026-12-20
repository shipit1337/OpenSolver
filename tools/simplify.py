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
With a solver that has prune_nodes the search is staged: each street is settled on its own tree, the streets
before it pruned to the choices made and the streets after it cut to a stand-in for both players (one bet size
near "stand_in" % of the pot, default 66, raises all-in only). The final solve then runs on the real tree with
every choice pruned out ("prune": false keeps the switched-off sizes in, masked).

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

Fixed sizes by line (any street mode, "full" included; tools/simplify_batch.py writes them from the Simplify
view's per-line texture rules):
    "line_sizes": [{"line": "aggressor", "bets": 1, "size": "75"}, ...]   first-bet nodes on the street whose
        previous street went that way get exactly that size ("x": check only); "line": "any" is every node
        (the flop bet); "force": true makes it a range bet (no check). Other nodes follow the street's mode.
    {"path": "B-X-B", "size": "27,150"}   a line_sizes entry may name the exact line instead (node_path's
        notation); the size may be a scheme ("27,150": those sizes only) or "all" (the tree's own sizes).
    "raise_paths": {"XC-XR": "70"}   the raise size on an exact raise line.
    "default_size": "45"   ("full" streets) every other first-bet node of the player bets only that size
        (or checks); nodes where it isn't one of the tree's sizes keep them all.
    "raise_sizes": {"1": "75", "2": "a"}   the raise size at nodes facing that many bets on the street
        (1 raise, 2 re-raise, 3 4-bet); the size must be one of the tree's raise sizes.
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
        if self.proc is None or self.proc.poll() is not None:
            return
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
    elif kind == "middle_straight_completes":  # a straight topping at 9 to K becomes possible
        mid = [set(range(lo, lo + 5)) for lo in range(3, 8)]
        hit = not _straight_possible(ranks_before, mid) and _straight_possible(ranks_after, mid)
    elif kind == "low_straight_completes":  # a wheel to 8-high straight becomes possible
        low = [set(range(lo, lo + 5)) for lo in range(0, 3)] + [{12, 0, 1, 2, 3}]
        hit = not _straight_possible(ranks_before, low) and _straight_possible(ranks_after, low)
    elif kind == "four_flush":  # the board (with this card) has four or more cards of one suit
        suits = suits_before + [s]
        hit = max(suits.count(x) for x in "cdhs") >= 4
    elif kind == "four_straight":  # four board ranks inside one straight: a one-card straight is possible
        hit = any(len(w & ranks_after) >= 4 for w in _straight_windows())
    else:
        raise ValueError(f"unknown protocol rule {kind!r}")
    return hit != bool(rule.get("not", False))


# turn/river card conditions (the Simplify view's turn and river rules): key -> protocol rule kind
CARD_CONDS = {
    "flush_completes": "flush_completes",            # the card brings a third card of a suit
    "broadway_straight": "broadway_straight_completes",  # T-A straight becomes possible
    "middle_straight": "middle_straight_completes",  # 9- to K-high straight becomes possible
    "low_straight": "low_straight_completes",        # wheel to 8-high straight becomes possible
    "overcard": "overcard",                          # higher than every card before it
    "board_pairs": "board_pairs",                    # pairs a card already on the board
    "four_flush": "four_flush",                      # the board has four cards of a suit
    "four_straight": "four_straight",                # four board cards to a straight (one-card straight)
    "card": "card",                                  # its rank is one of "ranks" ("AK")
}


def card_conditions_match(when, board: list[str], facing: str | None = None) -> bool:
    """`when` ({key: value} all must hold, or a list of those: any) against the node's newest card. Keys:
    CARD_CONDS; "card" takes the ranks ("AKQ"); the others true (or false: must not hold). On a raise node,
    "facing": ["27", "45"] holds when the bet (or raise) faced is one of those tree sizes ("a" the all-in);
    `facing` is that size at the node (facing_size), None where there is none."""
    if isinstance(when, list):
        return any(card_conditions_match(w, board, facing) for w in when)
    before, card = board[:-1], board[-1]
    for key, val in (when or {}).items():
        if key == "facing":
            want = {_norm_size(v) for v in (val if isinstance(val, (list, tuple)) else [val])}
            if facing is None or _norm_size(facing) not in want:
                return False
            continue
        if key not in CARD_CONDS:
            raise ValueError(f"unknown turn/river condition {key!r}")
        if key == "card":
            ranks = "".join(map(str, val)) if isinstance(val, (list, tuple)) else str(val)
            if not rule_matches({"when": "card", "ranks": ranks}, before, card):
                return False
        elif rule_matches({"when": CARD_CONDS[key]}, before, card) != bool(val):
            return False
    return True


def facing_size(cfg, node, street: str) -> str | None:
    """The tree size of the bet (or raise) the node's player faces, as the config writes it ("45", "a" for
    the all-in): the opponent's bet sizes (and leads) when facing a bet, its raise sizes when facing a raise,
    the one nearest the faced amount as % of the pot (raises as % of the pot after calling, like the config)."""
    p = node.player
    mine, faced = node.inv[p], node.inv[1 - p]
    if faced <= mine:
        return None
    if faced >= cfg.stack:
        return "a"
    pct = (faced - mine) * 100.0 / (node.dead + 2 * mine)
    sc = cfg.street(STREETS.index(street), 1 - p)
    specs = sc.raise_ if current_street_bets(node.id) >= 2 else list(sc.bet) + list(getattr(sc, "donk", []) or [])
    nums = []
    for t in _spec_texts(specs):
        try:
            nums.append((abs(float(t) - pct), t))
        except ValueError:
            pass
    return min(nums)[1] if nums else None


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


def current_street_bets(node_id: str) -> int:
    """How many bets and raises the node's own street has had so far: at a node facing a bet, 1 means a
    raise decision (R / XR), 2 a re-raise after being raised (BF), 3 a 4-bet (RF / XRF)."""
    parts = node_id.split(":")[2:]
    cur = []
    for t in parts:
        if len(t) == 2 and t[0].upper() in RANKS and t[1].lower() in "cdhs":
            cur = []
        else:
            cur.append(t)
    return sum(a.startswith("b") for a in cur)


def node_path(node_id: str, player: int) -> str:
    """The node's line in the trainer docs' notation, from `player`'s side: one code per street, hyphens
    between streets, made of that player's own actions (X check, B bet, C call, R raise), ending with the
    decision at the node (B for a bet, R for a raise when facing one). E.g. IP after a called flop bet and a
    called turn bet, on the river: "B-B-B"; OOP check-raising the turn after check-calling the flop: "XC-XR"."""
    parts = node_id.split(":")[2:]
    streets = [[]]
    for t in parts:
        if len(t) == 2 and t[0].upper() in RANKS and t[1].lower() in "cdhs":
            streets.append([])
        else:
            streets[-1].append(t)
    codes, pending = [], False
    for acts in streets:
        code, pending = "", False
        for i, a in enumerate(acts):
            if a.startswith("b"):
                sym, pending = ("R" if pending else "B"), True
            else:
                sym = "C" if pending else "X"
                pending = False
            if i % 2 == player:
                code += sym
        codes.append(code)
    codes[-1] += "R" if pending else "B"
    return "-".join(codes)


def path_is_lead(path: str, player: int) -> bool:
    """An OOP bet line whose previous street OOP called: a lead into the aggressor (a donk bet)."""
    p = path.split("-")
    return player == 0 and len(p) > 1 and p[-2].endswith("C") and p[-1] == "B"


def _sizes(s) -> list[str]:
    """A size entry as a list: "75" -> ["75"], a scheme "27,150" -> ["27", "150"]."""
    return [x.strip() for x in str(s).split(",") if x.strip()]


def line_entry_matches(entry: dict, node_id: str, player: int = 0) -> bool:
    """A street's "line_sizes" entry applies at this first-bet node: {"path": "B-X-B", ...} names the line
    exactly (see node_path); the older {"line": "any"|"aggressor"|"caller"|"checked", "bets": N?} looks at
    the previous street only."""
    if "path" in entry:
        return node_path(node_id, player) == entry["path"]
    line = entry.get("line", "any")
    if line != "any" and previous_street_line(node_id) != line:
        return False
    if "bets" in entry and previous_street_bets(node_id) != int(entry["bets"]):
        return False
    return True


def _size_key(s: str):
    try:
        return (0, float(s), s)
    except ValueError:  # geometric / multiplier sizes keep their place after the percentages
        return (1, 0.0, s)


def _spec_texts(specs) -> list[str]:
    return ["a" if sp.kind == "allin" else sp.text for sp in specs]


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


# ----- pruning ------------------------------------------------------------------------------------------------
# The solver's tree is made of card-free lines (add_line amounts), shared by every runout. A size switched off
# at every runout of a line can come out of the tree; one that some runouts still use has to stay (masked off
# at the others).

def _is_card(t: str) -> bool:
    return len(t) == 2 and t[0].upper() in RANKS and t[1].lower() in "cdhs"


def id_history(node_id: str) -> tuple[int, ...]:
    """A node id's actions as add_line amounts (each action's total investment by its player)."""
    inv, actor, out = [0, 0], 0, []
    for t in node_id.split(":")[2:]:
        if _is_card(t):
            actor = 0
            continue
        amt = int(t[1:]) if t.startswith("b") else max(inv)
        inv[actor] = amt
        out.append(amt)
        actor = 1 - actor
    return tuple(out)


def blocked_everywhere(known: dict, masks: dict) -> set[tuple[tuple[int, ...], int]]:
    """(line, bet amount) pairs switched off at every listed node of that line (every runout)."""
    groups: dict[tuple, list[str]] = {}
    for nid in known:
        groups.setdefault(id_history(nid), []).append(nid)
    out = set()
    for hist, nids in groups.items():
        off = None
        for nid in nids:
            m = masks.get(nid)
            if m is None:
                off = set()
                break
            here = {a for a, x in zip(known[nid], m) if x < 0}
            off = here if off is None else off & here
            if not off:
                break
        for a in off or ():  # a check or call never matches: prune_lines only looks at bets and raises
            out.add((hist, a))
    return out


def prune_lines(lines: list[list[int]], pruned: set) -> list[list[int]]:
    """The tree's lines without any pruned bet or raise (and what follows it)."""
    cands = set()
    for line in lines:
        inv, actor, acted, hist = [0, 0], 0, False, []
        for amt in line:
            aggressive = amt > max(inv)
            if aggressive and (tuple(hist), amt) in pruned:
                break
            hist.append(amt)
            if aggressive:
                cands.add(tuple(hist))
                inv[actor] = amt
                actor, acted = 1 - actor, True
            else:
                closes = inv[1 - actor] > inv[actor] or acted
                inv[actor] = amt
                actor, acted = (0, False) if closes else (1 - actor, True)
    prefixes = {c[:n] for c in cands for n in range(1, len(c))}
    return sorted((list(c) for c in cands if c not in prefixes), key=lambda l: " ".join(map(str, l)))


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
        line_sizes = st.get("line_sizes") or []
        fixed_raises = (st.get("raise_sizes") or {}) or (st.get("raise_paths") or {})
        if mode == "full" and not line_sizes and not fixed_raises and not st.get("default_size"):
            continue
        # a lead into the aggressor (donk): an old "caller" entry or a path whose previous street OOP called
        is_caller = lambda e: player == 0 and (e.get("line") == "caller" or path_is_lead(e.get("path", ""), 0))
        # the sizes the entries name (schemes split into their sizes; "x" check and "all" add none)
        entry_sizes = lambda es: [z for e in es
                                  for sz in [e.get("size") or ""] + [cr.get("size") or "" for cr in e.get("card_rules") or []]
                                  for z in _sizes(sz) if z.lower() not in ("x", "all")]
        if mode == "full":
            # the street keeps the tree's sizes; only the fixed sizes by line (and raises) are imposed
            si = STREETS.index(street)
            sc0 = cfg.street(si, player)
            # the tree's own sizes, which the nodes no line size settles keep (masked back to them)
            st = dict(st, _keep_bet=_spec_texts(sc0.bet), _keep_donk=_spec_texts(sc0.donk) if player == 0 else [])
            plans[street] = (mode, [], st, False)
            if not line_sizes:
                continue
            forced = entry_sizes(e for e in line_sizes if not is_caller(e))
            allsz = _spec_texts(sc0.bet) + forced
            sizes = sorted({s for s in allsz if s.lower() not in ("a", "allin", "x")}, key=_size_key)
            allin = any(s.lower() in ("a", "allin") for s in allsz)
            cname = street.capitalize() + "Config" + ("IP" if player == 1 else "")
            overrides[f"{cname}.BetSize"] = ", ".join(sizes + (["a"] if allin else []))
            if player == 0:
                caller = entry_sizes(e for e in line_sizes if is_caller(e))
                orig = _spec_texts(sc0.donk)
                dz = orig + caller
                dsizes = sorted({s for s in dz if s.lower() not in ("a", "allin", "x")}, key=_size_key)
                dallin = any(s.lower() in ("a", "allin") for s in dz)
                overrides[f"{cname}.DonkBetSize"] = ", ".join(dsizes + (["a"] if dallin else []))
                # leads the tree didn't have before are offered only where a line size asks for them
                plans[street] = (mode, [], st, bool(caller) and not orig)
            continue
        sc0 = cfg.street(STREETS.index(street), player)
        tree_bets = _spec_texts(sc0.bet)
        if mode == "auto" and st.get("sizes") == "tree":  # find the best size: every size the tree has here
            st = dict(st, sizes=tree_bets)
        # "all" in a line entry: the tree's own sizes there, so they stay in the tree and can be masked back to
        if any(z.lower() == "all" for e in line_sizes
               for z in [str(e.get("size") or "")] + [str(c.get("size") or "") for c in e.get("card_rules") or []]):
            st = dict(st, _keep_bet=tree_bets, _keep_donk=_spec_texts(sc0.donk) if player == 0 else [])
            line_sizes = line_sizes + [{"size": ",".join(tree_bets), "_never": True}]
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
        forced = entry_sizes(line_sizes)
        allsz = [s for c in cands for s in c] + forced
        sizes = sorted({s for s in allsz if s.lower() not in ("a", "allin", "x")}, key=_size_key)
        allin = any(s.lower() in ("a", "allin") for s in allsz)
        cname = street.capitalize() + "Config" + ("IP" if player == 1 else "")
        overrides[f"{cname}.BetSize"] = ", ".join(sizes + (["a"] if allin else []))
        donk_added = False
        if player == 0:  # OOP's leads into the previous aggressor use DonkBetSize when it is set
            # a protocol with a "caller" rule asks for those leads (donk bets) even where the config has none
            donk_rules = mode == "protocol" and any(r.get("line") == "caller" for r in st["profile_data"].get("rules", []))
            caller_line = any(is_caller(e) and entry_sizes([e]) for e in line_sizes)
            orig_donk = bool(tb.parse_config(spot_text).street(STREETS.index(street), 0).donk)
            overrides[f"{cname}.DonkBetSize"] = overrides[f"{cname}.BetSize"] if (
                donk_rules or caller_line or orig_donk) else ""
            donk_added = caller_line and not (donk_rules or orig_donk)
        plans[street] = (mode, cands, st, donk_added)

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

    result = {"player": spec["player"], "choices": {}, "timings": {}}
    known = {}        # node id -> its action amounts, for every node listed
    last_masks = {}   # node id -> the incentives last set there (what the solver holds now)

    def start_solver(tree_lines):
        u = Upi(exe, verbose)
        for l in setup:
            u.cmd(l)
        for l in tb.format_lines(tree_lines):
            u.cmd(l)
        if spec.get("threads"):
            u.cmd(f"set_threads {spec['threads']}")
        u.cmd("build_tree")
        for extra in spec.get("after_build", []):  # e.g. "set_rake 0.05 40"
            u.cmd(extra)
        if spec.get("algorithm"):
            u.cmd(f"set_algorithm {spec['algorithm']}")
        u.cmd(f"set_info_freq {spec.get('info_freq', 'auto')}")
        return u

    def prune_rebuild(u, masks):
        """Drop every action switched off in `masks` (node by node, board by board) and build the tree again."""
        u.cmd("clear_prune")
        items = [(nid, m) for nid, m in masks.items() if any(x < 0 for x in m)]
        for i in range(0, len(items), CHUNK):
            u.cmd("prune_nodes " + " ".join(
                f"{nid} {len(m)} " + " ".join("0" if x < 0 else "1" for x in m) for nid, m in items[i:i + CHUNK]))
        u.cmd("build_tree")
        for extra in spec.get("after_build", []):
            u.cmd(extra)
        if spec.get("algorithm"):
            u.cmd(f"set_algorithm {spec['algorithm']}")
        u.cmd(f"set_info_freq {spec.get('info_freq', 'auto')}")
        return len(items)

    def stage_lines(street):
        """The tree for settling `street`: the streets up to it as planned, every later street cut to a stand-in
        for both players (one bet size near 2/3 pot, raises all-in only, no leads), so the search is small."""
        si = STREETS.index(street)
        ov = {}
        for later in STREETS[si + 1:]:
            li = STREETS.index(later)
            for who in (0, 1):
                cname = later.capitalize() + "Config" + ("IP" if who == 1 else "")
                bets = [b for b in _spec_texts(cfg.street(li, who).bet)]
                nums = [b for b in bets if _size_key(b)[0] == 0 and b.lower() not in ("a",)]
                targets = spec.get("stand_in", 66)
                targets = targets if isinstance(targets, list) else [targets]
                picks = sorted({min(nums, key=lambda b: abs(float(b) - float(t))) for t in targets}, key=float)
                stand = ",".join(picks) if nums else (bets[0] if bets else "")
                ov[f"{cname}.BetSize"] = stand
                ov[f"{cname}.RaiseSize"] = "a"
                ov[f"{cname}.DonkBetSize"] = ""
        rows = [l for l in text.splitlines()
                if not (l.startswith("#") and l.count("#") >= 2 and l.split("#")[1] in ov)]
        rows += [f"#{k}#{v}" for k, v in ov.items() if v]
        c = tb.parse_config("\n".join(rows) + "\n")
        return tb.build_lines(c, tb.Node(STREETS.index(first_street), (0, 0), tb.OOP, False, None,
                                         removed=tuple(c.removed_lines), extra=tuple(c.extra_lines)))

    def set_masks_rec(masks):
        set_masks(upi, masks)
        last_masks.update(masks)

    def fbn(player_, ncards, raises=False):
        nodes = first_bet_nodes(upi, player_, ncards, raises)
        for n in nodes:
            known[n.id] = n.amounts
        return nodes

    upi = Upi.__new__(Upi)  # replaced below; keeps `finally` safe if the first start fails
    upi.proc = None
    try:
        # Staged search: each street is settled on its own tree, the streets before it cut to the choices
        # made (prune_nodes) and the streets after it cut to a stand-in for both players (one bet size near 2/3
        # pot, raises all-in only). Tested against searching the whole tree: the same or better EV for the
        # simplified player on every flop tried, 3-5x faster. Needs a solver with prune_nodes; an older one
        # searches the whole tree as before.
        staged = any(p[0] != "full" for p in plans.values())  # only runs that search need it
        if staged:
            probe = Upi(exe, verbose)
            try:
                probe.cmd("show_prune")
            except UpiError:
                staged = False
            probe.close()
        stage_full = False
        done_ids = set()
        if not staged:
            upi = start_solver(lines)
        search_acc = float(spec.get("search_accuracy", 1.0))

        # street by street: the nodes, a mask per candidate, then the choice; bets first, then raises
        def search_pick(label, nodes, cands, masks, st):
            """Search solves, one per candidate, then each node's best candidate by the player's EV."""
            scores = {nid: [None] * len(cands) for nid in masks}
            for ci, cand in enumerate(cands):
                set_masks_rec({nid: (ms[ci] if ms[ci] is not None else next(m for m in ms if m is not None))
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
            set_masks_rec(final)
            result["choices"][label] = {nid: " ".join(cands[i]) for nid, i in sorted(picks.items()) if i is not None}

        range_bet = set()  # nodes whose fixed line size is a range bet (the check taken away)
        default_nodes = set()  # nodes no line size settles that take the street's "default_size"

        def forced_for(street, nodes):
            """The nodes a fixed size by line settles (node id -> size), plus "x" at OOP leads the tree only
            has because a line size asked for them on other lines."""
            _, _, st, donk_added = plans[street]
            out = {}
            for node in nodes:
                hit = False
                for e in st.get("line_sizes") or []:
                    if line_entry_matches(e, node.id, node.player):
                        size, force = str(e.get("size") or ""), e.get("force")
                        # turn/river card rules: the first whose condition the node's new card meets
                        for cr in e.get("card_rules") or []:
                            if card_conditions_match(cr.get("when", {}), node.board):
                                size, force = str(cr.get("size") or ""), cr.get("force")
                                break
                        if size:  # "" (no rule hit, no "or else" size): the default size decides
                            out[node.id] = size
                            if force:
                                range_bet.add(node.id)
                            hit = True
                        break
                if not hit:
                    if donk_added and previous_street_line(node.id) == "caller":
                        out[node.id] = "x"
                    elif st.get("default_size"):
                        out[node.id] = str(st["default_size"])
                        default_nodes.add(node.id)
            return out

        def size_mask(node, size, force, st):
            """The mask for one node's fixed size: one size, a scheme ("27,150": those sizes only), "x" (check
            only) or "all" (every size the tree itself has there, none that a line added)."""
            if size.lower() == "all":
                if "_keep_bet" not in st:
                    return None
                lead = player == 0 and st["_keep_donk"] and previous_street_line(node.id) == "caller"
                try:
                    return scheme_mask(cfg, node, st["_keep_donk"] if lead else st["_keep_bet"])
                except (ArithmeticError, ValueError):
                    return None
            return scheme_mask(cfg, node, _sizes(size), force)

        def fixed_masks(nodes, fmap, force, label, st):
            fm = {}
            skipped_default = []
            for node in nodes:
                if node.id in fmap:
                    m = size_mask(node, fmap[node.id], force or node.id in range_bet, st)
                    if m is not None:
                        fm[node.id] = m
                    elif fmap[node.id].lower() == "all":
                        pass
                    elif node.id in default_nodes:
                        skipped_default.append(node.id)
                    elif verbose:
                        print(f"  {label}: {fmap[node.id]} is not a bet at {node.id}; left as the tree has it",
                              file=sys.stderr)
            if skipped_default and verbose:
                print(f"  {label}: the default size isn't a bet at {len(skipped_default)} nodes "
                      f"(e.g. {skipped_default[0]}); those keep the tree's sizes", file=sys.stderr)
            return fm

        for street in STREETS[STREETS.index(first_street):]:
            if street not in plans:
                continue
            mode, cands, st, _ = plans[street]
            if staged:
                t0 = time.time()
                upi.close()
                upi = start_solver(stage_lines(street))
                if last_masks:
                    prune_rebuild(upi, last_masks)
                done_ids = set(last_masks)  # already cut from this tree: not sent again
                try:
                    result.setdefault("stage_trees", {})[street] = upi.cmd("estimate_tree").strip()
                except UpiError:
                    pass
                result["timings"][f"{street} stage build"] = round(time.time() - t0, 2)
                # the final solve always restarts on the real tree with every choice pruned at once: a second
                # prune on this tree would clear the earlier streets' prunes (clear_prune) and bring them back
            nodes = fbn(player, STREET_CARDS[street])
            force = bool(st.get("force_bet"))
            fmap = forced_for(street, nodes)
            rest = [n for n in nodes if n.id not in fmap]
            if verbose:
                print(f"{street}: {len(nodes)} decision nodes ({len(fmap)} fixed by line), {len(cands)} candidates",
                      file=sys.stderr)
            fm = fixed_masks(nodes, fmap, force, street, st)
            set_masks_rec(fm)
            # later streets stay on their first candidate (or their fixed line size) during the search
            for later in STREETS[STREETS.index(street) + 1:]:
                if later in plans and not staged:
                    later_masks = {}
                    lnodes = fbn(player, STREET_CARDS[later])
                    lf = forced_for(later, lnodes)
                    for node in lnodes:
                        if node.id in lf:
                            m = size_mask(node, lf[node.id], node.id in range_bet, plans[later][2])
                        elif plans[later][1]:
                            m = scheme_mask(cfg, node, plans[later][1][0])
                        else:
                            m = None
                        if m:
                            later_masks[node.id] = m
                    set_masks_rec(later_masks)
            if rest and mode == "full" and st.get("line_sizes"):
                # sizes added for a line stay off the other lines: back to what the tree offered there
                keep = {}
                for node in rest:
                    lead = player == 0 and st["_keep_donk"] and previous_street_line(node.id) == "caller"
                    try:
                        m = scheme_mask(cfg, node, st["_keep_donk"] if lead else st["_keep_bet"])
                    except (ArithmeticError, ValueError):  # a size the mask can't price (geometric...)
                        m = None
                    if m is not None:
                        keep[node.id] = m
                set_masks_rec(keep)
            if rest and cands:
                masks = {node.id: [scheme_mask(cfg, node, c, force) for c in cands] for node in rest}
                if mode == "protocol":
                    prof = st["profile_data"]
                    picks = {node.id: cands.index([protocol_size(prof, node.board, node.id)]) for node in rest}
                else:
                    picks = search_pick(street, rest, cands, masks, st)
                apply(street, rest, cands, masks, picks)
            if fmap:
                set_masks_rec(fm)
                # only the nodes the size really applied at (a size that isn't a bet there leaves the tree's)
                result["choices"].setdefault(street, {}).update({nid: fmap[nid] for nid in sorted(fmap) if nid in fm})

            # raises: fixed sizes by how many bets the node faces, then one size per remaining node picked
            # the same way as the bets (facing a bet with two or more raise sizes)
            fixed_r = {str(k): _norm_size(v) for k, v in (st.get("raise_sizes") or {}).items()}
            # raise sizes by exact line ({"XC-XR": "70"}), ahead of the facing-level ones
            # a value may carry turn/river card rules: {"size": "70", "card_rules": [{"when": {...}, "size": "a"}]}
            path_r = dict(st.get("raise_paths") or {})

            def raise_pick(v, n):
                if not isinstance(v, dict):
                    return _norm_size(v)
                faced = facing_size(cfg, n, street)
                for cr in v.get("card_rules") or []:
                    if card_conditions_match(cr.get("when", {}), n.board, faced) and cr.get("size"):
                        return _norm_size(cr["size"])
                return _norm_size(v["size"]) if v.get("size") else None
            rcands = raise_candidates(cfg, st, street, player) if mode != "full" else []
            if fixed_r or path_r or len(rcands) >= 2:
                rnodes = fbn(player, STREET_CARDS[street], raises=True)
                label = f"{street} raises"
                rfix = {}
                for n in rnodes:
                    p = node_path(n.id, player)
                    pick = raise_pick(path_r[p], n) if p in path_r else None
                    if pick and pick != "all":
                        rfix[n.id] = pick
                    elif str(current_street_bets(n.id)) in fixed_r:
                        rfix[n.id] = fixed_r[str(current_street_bets(n.id))]
                if rfix:
                    rm = {}
                    for n in rnodes:
                        if n.id in rfix:
                            m = raise_mask(cfg, n, rfix[n.id])
                            if m is not None:
                                rm[n.id] = m
                            elif verbose:
                                print(f"  {label}: no {rfix[n.id]} raise at {n.id}; left as the tree has it",
                                      file=sys.stderr)
                    set_masks_rec(rm)
                rrest = [n for n in rnodes if n.id not in rfix]
                if rrest and len(rcands) >= 2:
                    if verbose:
                        print(f"{label}: {len(rrest)} decision nodes, {len(rcands)} candidates", file=sys.stderr)
                    rmasks = {node.id: [raise_mask(cfg, node, c) for c in rcands] for node in rrest}
                    apply(label, rrest, [[c] for c in rcands], rmasks,
                          search_pick(label, rrest, [[c] for c in rcands], rmasks, st))
                if rfix:
                    result["choices"].setdefault(label, {}).update({nid: rfix[nid] for nid in sorted(rfix)})

        if staged and not stage_full:  # the final solve runs on the real tree (every later-street size back), pruned below
            upi.close()
            upi = start_solver(lines)
            done_ids = set()
        try:  # a solver with prune_nodes drops switched-off actions node by node, board by board
            upi.cmd("show_prune")
            node_prune = True
        except UpiError:
            node_prune = False
        if spec.get("prune", True) and last_masks and node_prune:
            t0 = time.time()
            try:
                result["tree_memory_before"] = upi.cmd("estimate_tree").strip()
            except UpiError:
                pass
            upi.cmd("clear_prune")
            items = [(nid, m) for nid, m in last_masks.items() if any(x < 0 for x in m) and nid not in done_ids]
            for i in range(0, len(items), CHUNK):
                upi.cmd("prune_nodes " + " ".join(
                    f"{nid} {len(m)} " + " ".join("0" if x < 0 else "1" for x in m) for nid, m in items[i:i + CHUNK]))
            upi.cmd("build_tree")
            for extra in spec.get("after_build", []):
                upi.cmd(extra)
            if spec.get("algorithm"):
                upi.cmd(f"set_algorithm {spec['algorithm']}")
            upi.cmd(f"set_info_freq {spec.get('info_freq', 'auto')}")
            shown = upi.cmd("show_prune").split()
            result["pruned"] = {"nodes_listed": len(items), "pruned": int(shown[-1]) if shown else 0}
            try:
                result["tree_memory_after"] = upi.cmd("estimate_tree").strip()
            except UpiError:
                pass
            result["timings"]["prune and rebuild"] = round(time.time() - t0, 2)
            if verbose:
                print(f"pruned at {len(items)} nodes: {result.get('tree_memory_before', '?')} -> "
                      f"{result.get('tree_memory_after', '?')}", file=sys.stderr)
        elif spec.get("prune", True) and last_masks:
            # older solver: take out the sizes no runout uses (whole lines), a smaller tree to solve and to save
            pruned = blocked_everywhere(known, last_masks)
            small = prune_lines(lines, pruned) if pruned else lines
            if small != lines:
                t0 = time.time()
                upi.close()
                upi = start_solver(small)
                block = -2.0 * (cfg.stack + cfg.pot)
                again = {}
                for street in STREETS[STREETS.index(first_street):]:
                    for raises in (False, True):
                        for n in first_bet_nodes(upi, player, STREET_CARDS[street], raises):
                            old = last_masks.get(n.id)
                            if old is None:
                                continue
                            off = {a for a, m in zip(known[n.id], old) if m < 0}
                            m = [block if a in off else 0.0 for a in n.amounts]
                            if any(m):
                                again[n.id] = m
                set_masks(upi, again)
                result["pruned"] = {"lines_before": len(lines), "lines_after": len(small),
                                    "actions_removed": len(pruned)}
                result["timings"]["prune and rebuild"] = round(time.time() - t0, 2)
                if verbose:
                    print(f"pruned: {len(pruned)} actions no runout uses; {len(lines)} -> {len(small)} lines",
                          file=sys.stderr)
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
