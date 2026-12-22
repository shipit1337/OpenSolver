#!/usr/bin/env python3
"""End-to-end UPI tests: drives the solver binary over stdin/stdout like a PioSOLVER client.

Usage: python3 tests/test_upi.py ./solver [--big]

By default the multi-street checks run on a small tree (tens of MB) so `make test` fits in
< 4 GB of RAM. With --big they run on the real 25bb fixture tree instead (~6.4 GB float32,
~3.3 GB with small_strats) — use that on a large-RAM machine.
"""
import math
import random
import shutil
import os
import platform
import re
import time
import subprocess
import sys
import tempfile
import threading
import queue

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "data", "pio_25bbHU_2sizes.txt")
END = "END"


class Upi:
    def __init__(self, exe, env=None):
        self.p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        self.q = queue.Queue()
        self.solver_msgs = []
        threading.Thread(target=self._pump, daemon=True).start()
        self.send_raw("set_end_string " + END)
        self.read_response()  # banner lines are skipped until the first END

    def _pump(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def send_raw(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def _next(self, timeout=600):
        line = self.q.get(timeout=timeout)
        if line is None:
            raise RuntimeError("solver exited")
        return line

    def read_response(self, timeout=600):
        """Read one command response, collecting SOLVER: blocks separately."""
        out = []
        while True:
            line = self._next(timeout)
            if line.startswith("SOLVER:") and not out:
                if line == "SOLVER:":
                    block = []
                    while True:
                        l2 = self._next(timeout)
                        if l2 == END:
                            break
                        block.append(l2)
                    self.solver_msgs.append(block)
                else:
                    self.solver_msgs.append([line])
                continue
            if line == END:
                return "\n".join(out)
            out.append(line)

    def cmd(self, line, timeout=600):
        self.send_raw(line)
        return self.read_response(timeout)

    def close(self):
        try:
            self.send_raw("exit")
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)
    else:
        print("  ok:", msg)


def floats(s):
    return [float(x) for x in s.split()]


def hand_order(u):
    return u.cmd("show_hand_order").split()


def load_fixture(u, max_lines=None):
    """Feed the real PioViewer-generated tree script. Returns (range0_text, range1_text, floats0)."""
    r0 = r1 = None
    f0 = None
    n_lines = 0
    with open(FIXTURE) as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("#Range0#"):
                r0 = line[len("#Range0#"):]
            elif line.startswith("#Range1#"):
                r1 = line[len("#Range1#"):]
            if not line or line.startswith("#"):
                continue
            if line.startswith("set_range OOP"):
                f0 = floats(line.split(" ", 2)[2])
            if line.startswith("add_line"):
                n_lines += 1
                if max_lines is not None and n_lines > max_lines:
                    continue
            if line.startswith("build_tree"):
                continue
            resp = u.cmd(line)
            if "ERROR" in resp:
                raise RuntimeError(f"{line[:60]} -> {resp}")
    return r0, r1, f0


# Small default tree: same board/pot as the 25bb fixture, but tiny ranges and 10 lines, so the
# default run exercises build/solve/strategies/isomorphism/locking/save-load/lines in tens of MB.
SMALL_LINES = ["24 230 230", "24 24", "12 36 230 230", "12 12", "0 12 12", "0 12 36 36",
               "0 0", "0 0 20 20", "0 0 0 0 20 20", "0 0 0 0 0 24 24"]


def set_small_tree(u):
    u.cmd("set_board QhQc2c")
    u.cmd("set_range OOP AA,KK,QQ,JJ,TT,AK,AQ,AJs,KQ,QJs,JTs")
    u.cmd("set_range IP AA,KK,QQ,JJ,TT,99,AK,AQ,AJs,KQs")
    u.cmd("set_pot 0 0 40")
    u.cmd("set_eff_stack 230")
    u.cmd("set_isomorphism 1 0")
    u.cmd("clear_lines")
    for l in SMALL_LINES:
        resp = u.cmd("add_line " + l)
        if resp != "add_line ok!":
            raise RuntimeError(f"add_line {l} -> {resp}")


def solve_and_check(u, steps, max_expl):
    u.cmd("set_accuracy 0")
    u.cmd("set_info_freq 50")
    u.send_raw(f"go {steps} steps")
    check(u.read_response() == "go ok!", "go returns immediately")
    u.cmd("wait_for_solver")
    res = u.cmd("calc_results").split("\n")
    evo, evi = float(res[0].split(": ")[1]), float(res[1].split(": ")[1])
    expl = float(res[4].split(": ")[1])
    check(abs(evo + evi - 40) < 0.05, f"EV OOP + EV IP = pot ({evo:.3f} + {evi:.3f})")
    check(expl < max_expl, f"exploitability {expl:.4f} chips")
    check(any(m[0].startswith("SOLVER: stopped") for m in u.solver_msgs), "SOLVER: stopped message")
    check(any(m and m[0].startswith("running time") for m in u.solver_msgs), "SOLVER info block")
    return evo


def check_tree_shape(u, order):
    check(u.cmd("is_tree_present") == "true", "is_tree_present")
    node = u.cmd("show_node r").split("\n")
    check(node[0] == "r" and node[1] == "ROOT" and node[2] == "Qh Qc 2c " and node[3] == "0 0 40 ", "show_node r")
    node = u.cmd("show_node r:0").split("\n")
    check(node[1] == "OOP_DEC" and node[4].endswith("children"), "show_node r:0")
    kids = [k for k in u.cmd("show_children r:0").split("\n\n") if k.strip()]
    names = [k.split("\n")[1].split(":")[-1] for k in kids]
    check(names == ["b24", "b12", "c"], f"root actions in Pio order {names}")


def check_strategies(u, order, evo):
    st = [floats(l) for l in u.cmd("show_strategy r:0").split("\n")]
    check(len(st) == 3 and all(len(l) == 1326 for l in st), "show_strategy shape")
    live = [i for i in range(1326) if sum(l[i] for l in st) > 0]
    check(all(abs(sum(l[i] for l in st) - 1) < 1e-4 for i in live), "strategies sum to 1")
    board_blocked = [i for i, h in enumerate(order) if any(c in ("Qh", "Qc", "2c") for c in (h[:2], h[2:]))]
    check(all(sum(l[i] for l in st) == 0 for i in board_blocked), "board-blocked hands have 0 strategy")
    ev = u.cmd("calc_ev OOP r:0").split("\n")
    check(u.cmd("calc_ev OOP r:0 matchups") == ev[1], "matchup-only root weights match calc_ev byte for byte")
    evs, mus = floats(ev[0]), floats(ev[1])
    rng = floats(u.cmd("show_range OOP r:0"))
    # matchups are already weighted by the hand's reach (Pio semantics); EV is nan/inf off-range
    pairs = [(e, m) for e, m in zip(evs, mus) if m > 0]
    tot = sum(e * m for e, m in pairs) / sum(m for _, m in pairs)
    check(abs(tot - evo) < 0.05, f"calc_ev root average {tot:.3f} matches calc_results {evo:.3f}")
    # range after a bet = range * strategy
    rb = floats(u.cmd("show_range OOP r:0:b12"))
    check(all(abs(rb[i] - rng[i] * st[1][i]) < 1e-5 for i in range(1326)), "show_range after action = range * strategy")
    eq = u.cmd("calc_eq_node OOP r:0").split("\n")
    check(len(eq) == 3 and 0.3 < float(eq[2]) < 0.7, f"calc_eq_node total {float(eq[2]):.3f}")


def check_blocked_display(u, order):
    """Hands containing the turn or river card print 0 in show_strategy, as in Pio (a probe on Kh9h4h,
    turn Ah / river As: Pio's rows are 0 there, ours printed the never-reached hands' regret strategy)."""
    print("[show_strategy: hands blocked by the turn / river card print 0]")
    for node, cards in (("r:0:c:c:Ad", ("Ad",)), ("r:0:c:c:Ks:c:c:3h", ("Ks", "3h"))):
        rows = [floats(l) for l in u.cmd("show_strategy " + node).split("\n")]
        blocked = [i for i, h in enumerate(order) if h[:2] in cards or h[2:] in cards]
        check(all(r[i] == 0 for r in rows for i in blocked), f"{node}: hands with {'/'.join(cards)} print 0")
        live = [i for i in range(1326) if any(r[i] for r in rows)]
        check(live and all(abs(sum(r[i] for r in rows) - 1) < 1e-4 for i in live), f"{node}: live hands sum to 1")


def check_isomorphism(u, order):
    print("[isomorphism: QhQc2c: turn cards of suits d/s are equivalent (board uses h,c)]")
    a = floats(u.cmd("show_strategy r:0:c:c:7d").split("\n")[0])
    b = floats(u.cmd("show_strategy r:0:c:c:7s").split("\n")[0])
    idx = {h: i for i, h in enumerate(order)}

    def swap_ds(h):
        t = {"d": "s", "s": "d"}
        c1 = h[0] + t.get(h[1], h[1])
        c2 = h[2] + t.get(h[3], h[3])
        return idx.get(c1 + c2, idx.get(c2 + c1))

    dev = max(abs(a[i] - b[swap_ds(h)]) for i, h in enumerate(order))
    check(dev < 1e-6, f"7d and 7s turn strategies are suit-swapped copies (max dev {dev})")
    node = "r:0:c:c:7s"
    for p in ("IP", "OOP"):
        check(u.cmd(f"calc_ev {p} {node} matchups") == u.cmd(f"calc_ev {p} {node}").splitlines()[1],
              f"{p} matchup-only weights follow the dealt card and suit frame")
    n7s = u.cmd("show_node r:0:c:c:7s").split("\n")
    check(n7s[0] == "r:0:c:c:7s" and n7s[2] == "Qh Qc 2c 7s ", "show_node keeps requested isomorphic card")
    sp = u.cmd("show_children r:0:c:c")
    check(sp.count("child ") == 49, "SPLIT_NODE lists all 49 turn cards")


def check_hand_lines(u, order, cases=None):
    """show_hand_lines (extension, the viewer's runout lines): every row's weight and base are what
    show_range gives at the two ends of the line. show_range is the product of the action
    frequencies down to a node, so the weight of a line is the combos' range at its end times the
    opponent's range there that neither the combo nor the dealt cards block, and the base is the
    same at the node asked about. Runouts of every suit are checked, so the suit frames are too.

    The "$" rows (what the pots that end before a card, or two, have cost the player on that runout)
    are the same sum made here: over the rows that end before the cards, the chips show_node has the
    player in for at the row's end, less those at the node, times the row's weight with the cards
    taken out of both ranges. Their third field is the base of the rows with those cards, there
    also for the cards no row has (the hand's pot always ends before them). Their last is the same
    sum as the chips, over the chips the player called: at each of its calls on the row, what
    show_node has it behind the other player by.

    cases: (player, node, combos) to check in the tree that is loaded, in place of the small tree's
    own. Returns how many of the cases had early pots with chips called, and how many of the "$"
    rows checked had some called in a pot that ended after the first card."""
    own_cases = cases is None
    if own_cases:
        print("[show_hand_lines: rows agree with show_range at both ends of a line]")
    idx = {h: i for i, h in enumerate(order)}
    ranges = {}

    def rng(p, node):
        if (p, node) not in ranges:
            ranges[p, node] = floats(u.cmd(f"show_range {p} {node}"))
        return ranges[p, node]

    def weight(hero, node, combos, dealt):
        own, opp = rng(hero, node), rng("IP" if hero == "OOP" else "OOP", node)
        total = 0.0
        for c in combos:
            gone = {c[:2], c[2:]} | set(dealt)
            if {c[:2], c[2:]} & set(dealt) or not own[idx[c]]:
                continue
            total += own[idx[c]] * sum(x for h, x in zip(order, opp) if x and h[:2] not in gone and h[2:] not in gone)
        return total

    rnd = random.Random(467)
    pots, info, costly, deep, unseen, calls, deep_calls = {}, {}, 0, 0, 0, 0, 0

    def is_card(t):
        return len(t) == 2 and t[0] in "AKQJT98765432" and t[1] in "shdc"

    if own_cases:
        cases = [("IP", "r:0:c", ["AsKs", "AdKd"]), ("OOP", "r:0", ["JhJd"]), ("OOP", "r:0:c:c:7s", ["AhKs", "AdAc", "KdKc"])]
        # and a node where the hand faces a bet, on a turn card of a suit the tree does not store: the
        # first one both players get to, with the three combos that get there most
        for node in [f"r:0:c:c:{c}{way}" for c in ("7s", "As", "Td", "3s") for way in (":b20", ":c:b20")]:
            hero = "OOP" if node.endswith(":c:b20") else "IP"   # the one the bet is made to
            own = rng(hero, node)
            if sum(own) > 0.5 and sum(rng("IP" if hero == "OOP" else "OOP", node)) > 0.5:
                cases.append((hero, node, sorted(order, key=lambda h: -own[idx[h]])[:3]))
                break
        check(len(cases) == 4, "a turn bet that both players get to")
        # and the hands that bet the flop and call the all-in raise: pots that end before a card, called
        own = rng("OOP", "r:0:b24:b230:c")
        if sum(own) > 0.5 and sum(rng("IP", "r:0:b24:b230:c")) > 0.5:
            cases.append(("OOP", "r:0", sorted(order, key=lambda h: -own[idx[h]])[:3]))
        check(len(cases) == 5, "an all-in on the flop that is called")
    for hero, node, combos in cases:
        out = u.cmd(f"show_hand_lines {hero} {node} " + " ".join(combos)).split("\n")
        check(out[0] == "combos: " + " ".join(combos), f"{hero} {node}: the combos are echoed ({out[0]})")
        rows = [r.split(" ") for r in out[1:] if r and not r.startswith("$")]
        early = [r.split(" ") for r in out[1:] if r.startswith("$")]
        check(len(rows) > 20 and all(len(r) == 3 for r in rows), f"{hero} {node}: {len(rows)} rows of suffix, weight, base")
        check(out[1 + len(rows):] == [" ".join(r) for r in early], f"{hero} {node}: the \"$\" rows come last")
        board = len(u.cmd("show_node " + node).split("\n")[2].split())
        left, flop = 52 - board, board == 3       # the cards that can come (the cases are flop and turn nodes)
        check(len(early) == (left + left * (left - 1) if flop else left) and all(len(r) == 4 for r in early),
              f"{hero} {node}: a \"$\" row per card{' and per two cards' if flop else ''} that can come ({len(early)})")
        me = 0 if hero == "OOP" else 1

        def chips(at):
            if (at, me) not in pots:
                pots[at, me] = float(u.cmd("show_node " + at).split("\n")[3].split()[me])
            return pots[at, me]

        def called(end):
            """The chips the player has called between the node and `end`."""
            total, at = 0.0, node
            for t in end[len(node) + 1:].split(":") if len(end) > len(node) else []:
                if at not in info:
                    told = u.cmd("show_node " + at).split("\n")
                    info[at] = (told[1], [float(x) for x in told[3].split()[:2]])
                kind, pot = info[at]
                if t == "c" and kind == ("OOP_DEC", "IP_DEC")[me] and pot[1 - me] > pot[me]:
                    total += pot[1 - me] - pot[me]
                at += ":" + t
            return total

        ended = {}                                # cards dealt -> [(the node the pot ends at, chips)]
        for suffix, w, base in rows:
            toks = [t for t in suffix.split(":") if t != "."]
            if toks and toks[-1] == "~":
                continue
            dealt = tuple(t for t in toks if is_card(t))
            if len(dealt) + board < 5:
                ended.setdefault(dealt, []).append(":".join([node] + toks))
        check(sum(len(v) for v in ended.values()) > 0, f"{hero} {node}: pots end before the river")
        keys = [tuple(r[0].split(":")[1:]) for r in early]
        check(len(set(keys)) == len(keys) and all(is_card(c) for k in keys for c in k) and all(len(set(k)) == len(k) for k in keys),
              f"{hero} {node}: each names its cards, in the order dealt")
        # some at random, some on a card of the first combo (it is out of those), and the dearest
        picks = rnd.sample(early, 12) + [r for r in early if combos[0][:2] in r[0] or combos[0][2:] in r[0]][:6] \
            + sorted(early, key=lambda r: -float(r[1]))[:4]
        worst, big = 0.0, 0.0
        worst_call, big_call = 0.0, 0.0
        off = 0.0                                 # the bases, as a part of the node's
        whole = weight(hero, node, combos, ())
        for key, got, base, paid in picks:
            cards = tuple(key.split(":")[1:])
            part = [sum((chips(at) - chips(node)) * weight(hero, at, combos, cards) for at in ended.get(cards[:k], []))
                    for k in range(len(cards))]
            want = sum(part)
            worst, big = max(worst, abs(want - float(got))), max(big, want)
            paid_part = [sum(called(at) * weight(hero, at, combos, cards) for at in ended.get(cards[:k], [])) for k in range(len(cards))]
            want_call = sum(paid_part)
            worst_call, big_call = max(worst_call, abs(want_call - float(paid))), max(big_call, want_call)
            deep_calls += len(paid_part) == 2 and paid_part[1] > 0
            off = max(off, abs(weight(hero, node, combos, cards) - float(base)) / whole)
            deep += len(part) == 2 and part[1] > 0
        check(worst <= 1e-4 * big, f"{hero} {node}: the \"$\" rows are the early pots' chips (worst {worst:.2e} of {big:.4g})")
        check(off < 1e-4, f"{hero} {node}: and their bases match show_range (worst {off:.2e} of the node's)")
        check(worst_call <= 1e-4 * big, f"{hero} {node}: and their called chips are the calls' (worst {worst_call:.2e} of {big_call:.4g})")
        check(all(0 <= float(r[3]) <= float(r[1]) * (1 + 1e-5) + 1e-9 for r in early), f"{hero} {node}: called chips are a part of the chips")
        costly += big > 0
        calls += big_call > 0
        # the base is the one of the rows with those cards, and it is there for the cards without rows
        based = {}
        for suffix, w, base in rows:
            based[tuple(t for t in suffix.split(":") if is_card(t))] = float(base)
        same = [abs(float(b) - based[k]) / whole for (key, _, b, _), k in zip(early, keys) if k in based]
        bare = [float(b) for (key, _, b, _), k in zip(early, keys) if k not in based]
        check(len(same) > 40 and max(same) < 1e-4, f"{hero} {node}: a \"$\" row has the base of its cards' rows ({len(same)} of them)")
        gone = [k for k in keys if all(set(k) & {c[:2], c[2:]} for c in combos)]
        check(all(float(b) == 0 for (key, _, b, _), k in zip(early, keys) if k in gone),
              f"{hero} {node}: the base is 0 where the cards take every combo ({len(gone)} rows)")
        unseen += sum(b > 0 for b in bare)
        suits, worst = set(), 0.0
        deals = [r for r in rows if r[0].endswith("~")]
        for suffix, w, base in rnd.sample(rows, min(60, len(rows))) + rnd.sample(deals, min(20, len(deals))) + rows[:2]:
            toks = [t for t in suffix.split(":") if t not in ("~", ".")]
            dealt = [t for t in toks if len(t) == 2 and t[0] in "AKQJT98765432" and t[1] in "shdc"]
            suits.update(t[1] for t in dealt)
            end = ":".join([node] + toks)
            scale = max(float(base), 1e-9)
            worst = max(worst, abs(weight(hero, end, combos, dealt) - float(w)) / scale,
                        abs(weight(hero, node, combos, dealt) - float(base)) / scale)
        check(worst < 1e-4, f"{hero} {node}: weights and bases match show_range (worst {worst:.2e} of the base)")
        if node.count(":") < 4 and own_cases:
            check(suits == set("shdc"), f"{hero} {node}: runouts of all four suits checked")
        # among the rows of one runout the weights are how the hand is split: no more than the base
        by_cards = {}
        for suffix, w, base in rows:
            key = tuple(t for t in suffix.split(":") if len(t) == 2 and t[1] in "shdc" and t[0] in "AKQJT98765432")
            tot, b = by_cards.get(key, (0.0, float(base)))
            by_cards[key] = (tot + float(w), b)
        check(all(tot <= b * (1 + 1e-4) for tot, b in by_cards.values()), f"{hero} {node}: a runout's lines add up to no more than its base")
        check(abs(by_cards[()][0] - by_cards[()][1]) < 2e-3 * by_cards[()][1], f"{hero} {node}: before any card, the lines are all of it")
    if not own_cases:
        return calls, deep_calls
    check(costly >= 2 and deep > 0, f"the early pots cost chips in {costly} of the cases, {deep} times with pots that ended on the turn")
    check(calls >= 1, f"some of those chips were called in {calls} of the cases")
    print(f"  ({unseen} runouts that can come have no rows: the combos never see them)")
    # a river node deals no card: no "$" rows
    check("$" not in u.cmd("show_hand_lines OOP r:0:c:c:7s:c:c:3d AhKs AdAc"), "a river node has no \"$\" rows")
    # a combo that is not in the range, or on the board: just the header
    check(u.cmd("show_hand_lines OOP r:0 7h2d").split("\n$")[0] == "combos: 7h2d", "a combo outside the range has no rows")
    check(u.cmd("show_hand_lines OOP r:0 QhJh").split("\n$")[0] == "combos: QhJh", "a combo the board blocks has no rows")
    for bad in ("show_hand_lines", "show_hand_lines OOP r:0", "show_hand_lines OOP r:0 ZZ", "show_hand_lines XX r:0 AsKs",
                "show_hand_lines OOP r:0:zz AsKs"):
        check(u.cmd(bad).startswith("ERROR"), f"{bad!r} is an error")


def check_hand_lines_calls(u, order):
    """show_hand_lines' called chips where calls are made on both streets of pots that end before the
    river (the small tree has only the call of a flop all-in): a flop bet called and a turn all-in
    called or folded to, by either player, from the flop and from the turn. The same check as
    check_hand_lines, on the three hands that get to the end of each such line most."""
    print("[show_hand_lines: the called chips of pots that end on the turn]")
    for c in ("free_tree", "set_board KhQs7d", "set_range OOP AA,KK,QQ,JJ,AK,AQ,KQ,QJs,JTs",
              "set_range IP AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ", "set_pot 0 0 100", "set_eff_stack 150", "clear_lines",
              "add_line 50 50 150 150", "add_line 50 50 50 150 150", "add_line 0 50 50 150 150", "add_line 0 0 50 150 150",
              "build_tree", "set_accuracy 0", "go 60 steps", "wait_for_solver"):
        u.cmd(c)
    idx = {h: i for i, h in enumerate(order)}
    cases = []
    # (the player whose calls are looked for, the node asked about, the line that ends the pot)
    for hero, node, line in (("IP", "r:0", "b50:c:{}:b150:c"), ("OOP", "r:0", "b50:c:{}:c:b150:c"),
                             ("OOP", "r:0", "c:b50:c:{}:b150:f"), ("OOP", "r:0:c:c:{}", "b50:b150:c")):
        for card in ("2s", "9c", "Ad", "4h"):
            end = (node + ":" + line).format(card, card) if "{}" in node else node + ":" + line.format(card)
            own, opp = floats(u.cmd(f"show_range {hero} {end}")), floats(u.cmd(f"show_range {'IP' if hero == 'OOP' else 'OOP'} {end}"))
            if sum(own) > 0.5 and sum(opp) > 0.5:
                cases.append((hero, node.format(card), sorted(order, key=lambda h: -own[idx[h]])[:3]))
                break
    check(len(cases) >= 3, f"lines with a call that end on the turn are played ({len(cases)} of 4)")
    calls, deep = check_hand_lines(u, order, cases)
    check(calls >= 3 and deep > 0, f"chips were called in the early pots of {calls} of the cases, {deep} times after the first card")


def check_locking(u):
    print("[locking]")
    before = u.cmd("show_strategy r:0")
    u.cmd("lock_node r:0")
    u.cmd("go 20 steps")
    u.cmd("wait_for_solver")
    after = u.cmd("show_strategy r:0")
    bv, av = floats(before.replace("\n", " ")), floats(after.replace("\n", " "))
    check(max(abs(x - y) for x, y in zip(bv, av)) < 1e-4, "locked node strategy unchanged by solving")
    check("LOCKED" in u.cmd("show_node r:0"), "LOCKED flag")
    u.cmd("unlock_node r:0")
    pure = " ".join(["0"] * 1326 + ["1"] * 1326 + ["0"] * 1326)
    check(u.cmd("set_strategy r:0 " + pure) == "set_strategy ok!", "set_strategy")
    st2 = [floats(l) for l in u.cmd("show_strategy r:0").split("\n")]
    in_range = [i for i, w in enumerate(floats(u.cmd("show_range OOP r:0"))) if w > 0]
    check(all(abs(st2[1][i] - 1) < 1e-4 for i in in_range), "set_strategy round-trips (in-range hands)")


def check_lock_save_load(u):
    """Locks must survive dump_tree / load_tree (#200 part 1, persistence).

    The flags live in the node records and the combo mask in its own section, so a lock can be lost
    in three distinct ways: the flag, the mask, or the locked strategy itself. A lost flag is the
    dangerous one -- nothing looks wrong until the next solve quietly moves a strategy the user
    pinned, so this also re-solves after the reload and checks the locked combos did not budge.
    """
    print("[locks survive save / load]")
    u.cmd("unlock_node r:0")
    weights = floats(u.cmd("show_range OOP r:0"))
    in_range = [i for i, w in enumerate(weights) if w > 0]
    check(len(in_range) > 30, f"enough in-range combos to lock ({len(in_range)})")
    picked = in_range[::3]
    vec = ["0"] * 1326
    for i in picked:
        vec[i] = "1"
    check(u.cmd("combo_lock_node r:0 " + " ".join(vec)) == "combo_lock_node ok!", "combo_lock_node")
    check("COMBO_LOCKED" in u.cmd("show_node r:0"), "COMBO_LOCKED flag set")
    # Out-of-range combos cannot be locked (they have no local hand), so the readback is exactly the
    # in-range subset we asked for. Checking this before saving separates a mask bug from a save bug.
    got = [i for i, v in enumerate(floats(u.cmd("show_locked_combos r:0"))) if v > 0]
    check(got == picked, f"show_locked_combos returns the combos we locked ({len(got)} vs {len(picked)})")
    combos_before = u.cmd("show_locked_combos r:0")
    rows_before = [floats(l) for l in u.cmd("show_strategy r:0").split("\n")]
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "locked.cfr")
        check(u.cmd(f'dump_tree "{path}" lossless') == "dump_tree ok!", "dump_tree with a combo lock")
        u.cmd("free_tree")
        check(u.cmd(f'load_tree "{path}" full') == "load_tree ok!", "load_tree with a combo lock")
        check("COMBO_LOCKED" in u.cmd("show_node r:0"), "COMBO_LOCKED flag survives reload")
        check(u.cmd("show_locked_combos r:0") == combos_before, "locked combo set survives reload")
        rows_mid = [floats(l) for l in u.cmd("show_strategy r:0").split("\n")]
        dev = max(abs(a - b) for ra, rb in zip(rows_before, rows_mid) for a, b in zip(ra, rb))
        check(dev < 1e-6, f"strategy exact after lossless reload (max dev {dev:.2e})")
        u.cmd("go 30 steps")
        u.cmd("wait_for_solver")
        rows_after = [floats(l) for l in u.cmd("show_strategy r:0").split("\n")]
        dev_locked = max(abs(rows_before[k][i] - rows_after[k][i])
                         for k in range(len(rows_before)) for i in picked)
        check(dev_locked < 1e-4, f"reloaded lock still holds under solving (max dev {dev_locked:.2e})")
        # Guard against the above becoming vacuous: if those 30 iterations ever stop moving anything
        # (a no-op `go` after a reload, say), the lock check would pass no matter how broken the lock
        # is. The unlocked combos at the same node are the control and must move.
        rest = sorted(set(in_range) - set(picked))
        dev_free = max(abs(rows_before[k][i] - rows_after[k][i])
                       for k in range(len(rows_before)) for i in rest)
        # 3e-4 sits ~3x above the 1e-4 lock tolerance it guards and ~4x below the movement actually
        # observed here (1.3e-3): the tree is well converged by this point, so the control is small.
        check(dev_free > 3e-4,
              f"control: unlocked combos at the same node did move ({dev_free:.2e}), so the lock "
              f"check above is not vacuous")
        # A whole-node lock through the default (quantised) save: the flag is exact, the strategy is
        # only within the compression precision, like every other default-save strategy.
        u.cmd("unlock_node r:0")
        u.cmd("lock_node r:0")
        rows_before = [floats(l) for l in u.cmd("show_strategy r:0").split("\n")]
        q = os.path.join(td, "locked_q.cfr")
        check(u.cmd(f'dump_tree "{q}"') == "dump_tree ok!", "dump_tree (default) with a node lock")
        u.cmd("free_tree")
        u.cmd(f'load_tree "{q}" full')
        check("LOCKED" in u.cmd("show_node r:0"), "LOCKED flag survives a default (quantised) save")
        rows_after = [floats(l) for l in u.cmd("show_strategy r:0").split("\n")]
        dev = max(abs(a - b) for ra, rb in zip(rows_before, rows_after) for a, b in zip(ra, rb))
        check(dev < 1.0 / 2047 + 1e-6, f"locked strategy within 11-bit precision (max dev {dev:.2e})")
        u.cmd("unlock_node r:0")


def check_save_load(u, strat_path, deep_paths=(), whole_tree=False):
    print("[save / load]")
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "t.cfr")
        check(u.cmd(f'dump_tree "{path}" lossless') == "dump_tree ok!", "dump_tree lossless")
        check(u.cmd(f'check_tree_health "{path}"') == "File OK", "check_tree_health")
        meta = u.cmd(f'show_metadata "{path}"').split("\n")
        check(meta[1] == "ROOT" and meta[2].rstrip() == "Qh Qc 2c", f"show_metadata ({meta[2]!r})")
        s_before = u.cmd("show_strategy " + strat_path)
        deep_before = [u.cmd("show_strategy " + d) for d in deep_paths]
        bad = [d for d, r in zip(deep_paths, deep_before) if r.startswith("ERROR") or len(r.split()) < 10]
        check(not bad, f"deep test nodes exist {bad}")
        all_before = u.cmd("print_all_strats") if whole_tree else None
        u.cmd("free_tree")
        check(u.cmd("is_tree_present") == "false", "free_tree")
        # Default (fast) load is lazy: node data is decompressed per street segment on first access.
        check(u.cmd(f'load_tree "{path}"') == "load_tree ok!", "load_tree")
        check("FAST_LOAD" in u.cmd("show_node r"), "fast load flag")
        deep_after = [u.cmd("show_strategy " + d) for d in reversed(deep_paths)][::-1]
        check(deep_after == deep_before, f"lazy reads of {len(deep_paths)} deep nodes (deepest first) are exact")
        check(u.cmd("show_strategy " + strat_path) == s_before, "strategy identical after reload")
        if whole_tree:
            check(u.cmd("print_all_strats") == all_before, "every strategy identical after lazy load")
            u.cmd("free_tree")
            check(u.cmd(f'load_tree "{path}" full') == "load_tree ok!", "load_tree full")
            check(u.cmd("print_all_strats") == all_before, "every strategy identical after full load")
        # Default saves keep only the displayed strategies, quantised to set_compression_precision bits
        # (11): frequencies within 1/2047 and far smaller. The flop-only workflow: save no_turns, browse,
        # and the later streets are re-solved on demand.
        sizes = {"lossless": os.path.getsize(path)}
        for opt in ("", "no_turns"):
            q = os.path.join(td, f"q{opt}.cfr")
            check(u.cmd(f'dump_tree "{q}" {opt}'.rstrip()) == "dump_tree ok!", f"dump_tree {opt or '(default)'}")
            sizes[opt or "default"] = os.path.getsize(q)
            u.cmd("free_tree")
            u.cmd(f'load_tree "{q}"')
            got = [u.cmd("show_strategy " + d) for d in (strat_path,) + (tuple(deep_paths) if not opt else ())]
            want = [s_before] + (deep_before if not opt else [])
            diff = max(abs(float(x) - float(y)) for a, b in zip(want, got) for x, y in zip(a.split(), b.split()))
            check(diff < 1.0 / 2047 + 1e-6, f"{opt or 'default'} save: strategies within 11-bit precision (max diff {diff:.2e})")
            if opt and deep_paths:
                turn = deep_paths[0]
                r = u.cmd("show_strategy " + turn)
                check(not r.startswith("ERROR") and "ALREADY_RECALCED" in u.cmd("show_node " + turn),
                      f"no_turns save: {turn} re-solved on demand")
            u.cmd("free_tree")
            u.cmd(f'load_tree "{path}" full')
        check(sizes["default"] * 2 < sizes["lossless"] and sizes["no_turns"] * 10 < sizes["default"],
              f"save sizes: lossless {sizes['lossless'] >> 10} KB > default {sizes['default'] >> 10} KB > no_turns {sizes['no_turns'] >> 10} KB")
        small = os.path.join(td, "small.cfr")
        res_before = u.cmd("calc_results")
        u.cmd(f'dump_tree "{small}" no_rivers lossless')
        check(os.path.getsize(small) < os.path.getsize(path), "no_rivers save is smaller")
        if deep_paths:
            u.cmd("free_tree")
            u.cmd(f'load_tree "{small}"')
            flags = u.cmd("show_node r")
            check("INCOMPLETE_TREE" in flags and "FAST_LOAD" in flags, "no_rivers: incomplete + fast-load flags")
            check(u.cmd("show_strategy " + strat_path) == s_before, "no_rivers: lazily loaded strategy exact")
            check(u.cmd("rebuild_tree").startswith("ERROR"), "rebuild_tree needs load_all_nodes")
            # The rivers are unsolved until browsed: calc_results reports the solve behind the save, as
            # Pio does, also after re-saving the truncated tree (#195).
            check(u.cmd("calc_results") == res_before, "no_rivers: calc_results is the saved solve's")
            again = os.path.join(td, "again.cfr")
            u.cmd(f'dump_tree "{again}" no_rivers')
            u.cmd("free_tree")
            u.cmd(f'load_tree "{again}"')
            check(u.cmd("calc_results") == res_before, "re-saved no_rivers: calc_results carried over")
            u.cmd("free_tree")
            u.cmd(f'load_tree "{path}"')
            u.cmd("set_equal_strats")  # must not be undone by later lazy reads of the file
            eq_lazy = [u.cmd("show_strategy " + d) for d in deep_paths]
            u.cmd("free_tree")
            u.cmd(f'load_tree "{path}" full')
            u.cmd("set_equal_strats")
            eq_full = [u.cmd("show_strategy " + d) for d in deep_paths]
            check(eq_lazy == eq_full and eq_lazy[0] != deep_before[0], "set_equal_strats on a lazily loaded tree sticks")
            u.cmd("free_tree")
            u.cmd(f'load_tree "{small}"')
        # The tree must not depend on the temp file any more (it is corrupted, then deleted, below).
        check(u.cmd("load_all_nodes") == "load_all_nodes ok!", "load_all_nodes")
        with open(path, "r+b") as f:
            f.seek(200)
            f.write(b"\xff\xfe\xfd")
        check(u.cmd(f'check_tree_health "{path}"') == "File CORRUPTED", "corruption detected")


def check_lines(u, min_lines):
    print("[lines]")
    lines = u.cmd("show_all_lines").split("\n")
    check(lines[0] == "r" and lines[1] == "r:0" and len(lines) > min_lines, f"show_all_lines ({len(lines)} lines)")
    f_c = float(u.cmd("calc_line_freq r:0:c"))
    f_b1 = float(u.cmd("calc_line_freq r:0:b12"))
    f_b2 = float(u.cmd("calc_line_freq r:0:b24"))
    check(abs(f_c + f_b1 + f_b2 - 1) < 1e-4, f"root action frequencies sum to 1 ({f_c + f_b1 + f_b2:.5f})")
    wins = u.cmd("show_win_evs OOP r:0:c:c:?:c:c:?:c:c").split()
    check(len(wins) == 3 and float(wins[0]) == 40 and float(wins[1]) == 0 and float(wins[2]) == 20,
          f"show_win_evs check-down {wins}")


def run_big_tree(u, order):
    """The real 25bb fixture tree (~6.4 GB float32 / ~3.3 GB small_strats); behind --big."""
    print("[build + solve the real Pio script tree]")
    est = u.cmd("estimate_schematic_tree")
    check("MB" in est, "estimate_schematic_tree")
    # 6.4 GB in float32: pin 16-bit storage so the tree fits 16 GB machines and the save/load round
    # trip below is exact (auto mode could otherwise save float32 and reload compressed, see #40).
    u.cmd("small_strats on")
    check(u.cmd("build_tree") == "build_tree ok!", "build_tree")
    check_tree_shape(u, order)
    u.cmd("set_accuracy 0.2")
    u.cmd("set_info_freq 50")
    u.send_raw("go 300 steps")
    check(u.read_response() == "go ok!", "go returns immediately")
    u.cmd("wait_for_solver")
    res = u.cmd("calc_results").split("\n")
    evo, evi = float(res[0].split(": ")[1]), float(res[1].split(": ")[1])
    expl = float(res[4].split(": ")[1])
    check(abs(evo + evi - 40) < 0.05, f"EV OOP + EV IP = pot ({evo:.3f} + {evi:.3f})")
    check(expl < 0.4, f"exploitability {expl:.4f} chips (< 1% pot)")
    check(any(m[0].startswith("SOLVER: stopped") for m in u.solver_msgs), "SOLVER: stopped message")
    check(any(m and m[0].startswith("running time") for m in u.solver_msgs), "SOLVER info block")

    print("[strategies / ranges / EVs]")
    check_strategies(u, order, evo)
    check_isomorphism(u, order)
    check_locking(u)
    check_save_load(u, "r:0:c:b24")
    check_lock_save_load(u)
    check_lines(u, 100)


def run_small_tree(u, order):
    """Default: the same coverage on a small tree that fits in a few hundred MB."""
    print("[build + solve a small multi-street tree] (25bb fixture skipped; run with --big for it)")
    set_small_tree(u)
    est = u.cmd("estimate_schematic_tree")
    check("MB" in est, f"estimate_schematic_tree ({est.splitlines()[-1]})")
    check(u.cmd("build_tree") == "build_tree ok!", "build_tree")
    check_tree_shape(u, order)
    evo = solve_and_check(u, 400, 0.1)

    print("[strategies / ranges / EVs]")
    check_strategies(u, order, evo)
    check_isomorphism(u, order)
    check_blocked_display(u, order)
    check_hand_lines(u, order)
    check_locking(u)
    check_save_load(u, "r:0:c:b12", deep_paths=("r:0:c:c:3d", "r:0:c:b12:c:Ad:c", "r:0:c:c:Ks:c:c:3h", "r:0:b12:c:7d:c:c:9s"),
                    whole_tree=True)
    check_lock_save_load(u)
    check_lines(u, 10)


def check_calc_eq_preflop_exact(u):
    print("[calc_eq_preflop: exact equities match recorded PioSOLVER output]")
    u.cmd("set_range OOP 22+,A2s+,K9s+,Q9s+,J9s+,T9s,ATo+,KJo+")
    u.cmd("set_range IP 22+,A2s+,K5s+,Q8s+,J8s+,T8s+,97s+,87s,76s,A2o+,K9o+,QTo+,JTo")
    r = u.cmd("calc_eq_preflop OOP").split("\n")
    eq = floats(r[0])
    # Recorded Pio output (issue #5): classes AA AKs AKo KK AQs AQo KQo KQs and the total.
    want = [0.850457072, 0.653672099, 0.636298418, 0.760216177,
            0.627568841, 0.608110905, 0.491490602, 0.517899454]
    ok8 = all(abs(a - b) < 1e-6 for a, b in zip(eq[:8], want))
    check(len(eq) == 169 and ok8, f"first 8 class equities match Pio to 1e-6 ({eq[:8]})")
    check(abs(float(r[2]) - 0.550421774) < 1e-6, f"total equity matches Pio ({r[2]})")
    # #125: Pio prints nan, not 0, for classes with no matchups (probe4: all 169 classes).
    toks, mu = r[0].split(), floats(r[1])
    check(all((t == "nan") == (m == 0) for t, m in zip(toks, mu)) and "nan" in toks,
          "classes with 0 matchups print nan, like Pio")
    check(r[0] == " ".join(toks) + " " and r[1].endswith(" "), "equity and matchup lines end in a space, like Pio")
    check(len(r[2].lstrip("0.")) == 9, f"total printed with 9 significant digits like Pio's 0.550421774 ({r[2]})")


def check_output_format(u):
    """Byte-level format details matched against PioSOLVER 3.10.1 (#125)."""
    print("[output format: trailing spaces, %.9g, blank lines (#125)]")
    for c in ("free_tree", "set_board KhQs7d4c2s", "set_range OOP AA,KK,QQ,77,44,22,AK,AQ,KQ,QJs,JTs,T9s",
              "set_range IP AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s", "set_pot 0 0 100", "set_eff_stack 200",
              "clear_lines", "add_line 75 200", "add_line 0 75 200", "add_line 0 50", "build_tree",
              "set_accuracy 5", "go", "wait_for_solver"):
        u.cmd(c)
    ho = u.cmd("show_hand_order")
    check(ho.endswith("AsAh ") and len(ho.split()) == 1326, "show_hand_order ends in a space")
    ev = u.cmd("calc_ev OOP r:0").split("\n")
    check(len(ev) == 2 and all(l.endswith(" ") and len(l.split()) == 1326 for l in ev),
          "calc_ev: both 1326-value lines end in a space")
    st = u.cmd("show_strategy r:0").split("\n")
    check(all(l.endswith(" ") for l in st), "show_strategy lines end in a space")
    # %.9g of the float: the nearest float to 0.3 prints as 0.300000012 (we used to print 0.3).
    u.cmd("set_range OOP AA:0.3")
    rng = u.cmd("show_range OOP")
    check("0.300000012 " in rng and rng.endswith(" ") and len(rng.split()) == 1326,
          "floats print as %.9g of the float32, like Pio (0.3 -> 0.300000012)")
    # A pair of digits alone is a hand, not one of 1326 weights (#501).
    said = u.cmd("set_range OOP 22")
    rng = u.cmd("show_range OOP").split()
    check(said == "set_range ok!" and len(rng) == 1326 and rng.count("1") == 6 and rng.count("0") == 1320,
          "set_range 22: the six combos of deuces, not one weight")
    check(u.cmd("set_range OOP 0.5") == "ERROR: set_range expected 1326 weights, got 1",
          "set_range with one number that is no hand: still the weights error")
    u.cmd("set_range OOP AA:0.3")
    for c in ("show_strategy_pp r:0", "calc_ev_pp OOP r:0", "calc_eq_pp OOP"):
        out = u.cmd(c)
        check(out.endswith("\n") and not out.endswith("\n\n"), f"{c.split()[0]} ends with one blank line, like Pio")
    # show_locked_combos: the blank line only at a locked node; a node never locked answers the bare line
    # (Pio 3.10.1, probe of 2026-11-07)
    out = u.cmd("show_locked_combos r:0")
    check(not out.endswith("\n") and len(out.split()) == 1326, "show_locked_combos at an unlocked node: no blank line, like Pio")
    u.cmd("lock_node r:0")
    out = u.cmd("show_locked_combos r:0")
    check(out.endswith("\n") and not out.endswith("\n\n"), "show_locked_combos at a locked node ends with one blank line, like Pio")
    u.cmd("unlock_node r:0")
    check(u.cmd("echo").startswith("ERROR: echo"), "echo without an argument is an error, like Pio")
    check(u.cmd("set_incentives_node r:0 1 2") == "set_incentives_node ok!", "set_incentives_node")
    inc = u.cmd("show_incentives r:0")
    check(inc == "1.000000 2.000000 ", f"show_incentives prints '%f ' per action like Pio ({inc!r})")
    u.cmd("clear_incentives r:0")


def check_simplify_commands(u):
    """The bulk extensions tools/simplify.py uses: first_bet_nodes, node_evs, set_incentives_nodes, restart_discount."""
    print("[simplify helpers: first_bet_nodes, node_evs, set_incentives_nodes, restart_discount]")
    for c in ("free_tree", "set_board KhQs7d4c2s", "set_range OOP AA,KK,QQ,77,44,22,AK,AQ,KQ,QJs,JTs,T9s",
              "set_range IP AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s", "set_pot 0 0 100", "set_eff_stack 200",
              "clear_lines", "add_line 75 200", "add_line 0 75 200", "add_line 0 50", "build_tree",
              "set_accuracy 5", "go", "wait_for_solver"):
        u.cmd(c)
    oop = u.cmd("first_bet_nodes OOP 5").split("\n")
    check(oop == ["r:0|Kh Qs 7d 4c 2s |0 0 100|75 0 "], f"first_bet_nodes OOP: the root, check and bet ({oop})")
    ip = u.cmd("first_bet_nodes IP 5").split("\n")
    check(len(ip) == 1 and ip[0].startswith("r:0:c|") and sorted(ip[0].split("|")[3].split()) == ["0", "50", "75"],
          f"first_bet_nodes IP: the stab after the check, not the raise spot ({ip})")
    pp = float(u.cmd("calc_ev_pp OOP r:0").split("\n")[0].split()[1])
    ev = [float(x) for x in u.cmd("node_evs OOP r:0 r:0:c").split()]
    check(len(ev) == 2 and abs(ev[0] - pp) < 1e-3, f"node_evs matches calc_ev_pp's EV line ({ev} vs {pp})")
    rz = u.cmd("first_bet_nodes OOP 5 raises")
    check(rz == "", f"first_bet_nodes raises: one raise size per node in this tree, nothing to choose ({rz!r})")
    check(u.cmd("first_bet_nodes OOP 5 bogus").startswith("ERROR"), "first_bet_nodes: a bad third word is an error")
    check(u.cmd("set_incentives_nodes r:0 2 1 2 r:0:c 3 0 -5 0") == "set_incentives_nodes ok!", "set_incentives_nodes")
    check(u.cmd("show_incentives r:0") == "1.000000 2.000000 " and
          u.cmd("show_incentives r:0:c").split() == ["0.000000", "-5.000000", "0.000000"],
          "set_incentives_nodes sets each node's values")
    check(u.cmd("set_incentives_nodes r:0 3 1 2").startswith("ERROR"), "set_incentives_nodes: wrong count is an error")
    check(u.cmd("restart_discount") == "restart_discount ok!", "restart_discount")
    u.cmd("go")
    u.cmd("wait_for_solver")
    u.cmd("clear_incentives")


def check_prune_nodes(u):
    """prune_nodes: the next build leaves the listed actions out, on that node's board only; saves keep the list."""
    print("[prune_nodes / clear_prune / show_prune]")
    for c in ("free_tree", "set_board KhQs7d4c", "set_range OOP AA,KK,QQ,77,44,22,AK,AQ,KQ,QJs,JTs,T9s",
              "set_range IP AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s", "set_pot 0 0 100", "set_eff_stack 200",
              "clear_lines", "add_line 0 50", "add_line 0 75", "add_line 0 0 50", "add_line 0 0 75",
              "add_line 0 0 0 50", "add_line 0 0 0 75", "build_tree"):
        u.cmd(c)
    kids = lambda n: re.findall(r"^(r:\S+)$", u.cmd(f"show_children {n}"), re.M)
    check(u.cmd("prune_nodes r:0:c 3 1 0 1 r:0 9 1").startswith("ERROR") and u.cmd("show_prune").split()[1] == "0",
          "prune_nodes: a bad entry is an error and lists nothing")
    check(u.cmd("prune_nodes r:0:c:c:2s 3 0 0 0").startswith("ERROR"), "prune_nodes: a node keeps an action")
    check(u.cmd("prune_nodes r:0:c 3 1 0 1 r:0:c:c:2s 3 0 1 1") == "prune_nodes ok!", "prune_nodes")
    check(kids("r:0:c") == ["r:0:c:b75", "r:0:c:b50", "r:0:c:c"], "the current tree is unchanged until build_tree")
    u.cmd("build_tree")
    check(u.cmd("show_prune").split() == ["listed", "2", "pruned", "2"], "show_prune after the build")
    check(kids("r:0:c") == ["r:0:c:b75", "r:0:c:c"], f"the turn node lost its 50 bet ({kids('r:0:c')})")
    check(kids("r:0:c:c:2s") == ["r:0:c:c:2s:b50", "r:0:c:c:2s:c"] and len(kids("r:0:c:c:3s")) == 3,
          "the river node is pruned on the 2s only")
    u.cmd("set_accuracy 5")
    u.cmd("go")
    u.cmd("wait_for_solver")
    path = os.path.join(tempfile.mkdtemp(), "pruned.cfr")
    check(u.cmd(f"dump_tree {path} full") == "dump_tree ok!" and u.cmd(f"load_tree {path}") == "load_tree ok!",
          "a pruned tree saves and loads")
    check(kids("r:0:c") == ["r:0:c:b75", "r:0:c:c"] and len(kids("r:0:c:c:2s")) == 2, "the loaded tree is pruned too")
    u.cmd("clear_prune")
    u.cmd("build_tree")
    check(len(kids("r:0:c")) == 3 and u.cmd("show_prune").split()[3] == "0", "clear_prune: the next build is whole")
    # a river node is keyed by its turn card too: 2s-then-3s and 3s-then-2s are different nodes on the same cards
    for c in ("free_tree", "set_board KhQs7d", "clear_lines", "add_line 0 0 0 0 0 50", "add_line 0 0 0 0 0 75", "build_tree",
              "prune_nodes r:0:c:c:2s:c:c:3s:c 3 0 1 1", "build_tree"):
        u.cmd(c)
    check(len(kids("r:0:c:c:2s:c:c:3s:c")) == 2 and len(kids("r:0:c:c:3s:c:c:2s:c")) == 3,
          "prune_nodes on a river node leaves the same cards in the other order alone")
    u.cmd("clear_prune")


def check_calc_ev_zero_reach(u):
    """calc_ev for an in-range hand that never reaches the node: its counterfactual EV, finite (#247)."""
    print("[calc_ev: in-range hands with zero reach]")
    set_small_tree(u)
    check(u.cmd("build_tree") == "build_tree ok!", "build_tree")
    u.cmd("set_accuracy 0")
    u.cmd("go 60 steps")
    u.cmd("wait_for_solver")
    order = u.cmd("show_hand_order").split()
    kids = re.findall(r"^r:0:(\w+)$", u.cmd("show_children r:0"), re.M)
    check("c" in kids and len(kids) >= 2, f"root actions {kids}")
    rows = [floats(l) for l in u.cmd("show_strategy r:0").split("\n")]
    aa = [i for i, h in enumerate(order) if h[0] == "A" and h[2] == "A"]
    for i in aa:   # OOP checks AA always: AA reaches every bet node with exactly 0
        for k, tok in enumerate(kids):
            rows[k][i] = 1.0 if tok == "c" else 0.0
    u.cmd("set_strategy r:0 " + " ".join(" ".join(f"{x:.6g}" for x in r) for r in rows))
    u.cmd("unlock_node r:0")
    u.cmd("lock_node r:0")
    u.cmd("go 30 steps")
    u.cmd("wait_for_solver")
    bet = "r:0:" + next(t for t in kids if t != "c")
    reach = floats(u.cmd(f"show_range OOP {bet}"))
    ev, mu = (floats(l) for l in u.cmd(f"calc_ev OOP {bet}").split("\n"))
    check(all(reach[i] == 0 and mu[i] == 0 for i in aa), "AA never reaches the bet node (reach and matchups 0)")
    check(all(math.isfinite(ev[i]) and -300 < ev[i] < 300 for i in aa),
          f"AA still gets a finite EV there, like Pio (#247): {[round(ev[i], 2) for i in aa[:3]]}")
    # out of OOP's range (22 without the board's deuce): still cfv / 0 or nan
    out = [i for i, h in enumerate(order) if h[0] == "2" and h[2] == "2" and "2c" not in h]
    check(out and all(not math.isfinite(ev[i]) for i in out), "hands outside the range stay inf / nan")
    u.cmd("unlock_node r:0")
    u.cmd("free_tree")


def on_the_cpu(exe, check_fn):
    """A check that compares two solves of a flop tree, run in a solver of its own on the CPU: Apple Silicon's
    default for a flop tree is the CPU and GPU together (#589), whose share is set from timings, so two solves
    of one tree can differ in the last digits when the machine is busy. The main session keeps its default."""
    v = Upi(exe)
    try:
        v.cmd("set_algorithm v4_large")
        check_fn(v)
    finally:
        v.close()


def check_threads_auto(u):
    """#276: under the default thread count a whole-tree solve times iterations 18-23, alternating every
    hardware thread and half of them, keeps the faster, and says so; results are those of any explicit count."""
    print("[default thread count: tuned per tree]")
    setup = ["set_range OOP AA,KK,QQ,JJ,TT,AK,AQ,KQ,QJs,JTs", "set_range IP AA,KK,QQ,JJ,TT,99,AK,AQ,KQ,KJ,QJ",
             "set_board KhQs7d", "set_pot 0 0 100", "set_eff_stack 150", "clear_lines", "add_line 0 50", "add_line 50 150"]

    def solve(threads):
        u.cmd("free_tree")
        for c in setup:
            u.cmd(c)
        u.cmd(f"set_threads {threads}")
        u.cmd("build_tree")
        u.cmd("set_accuracy 0")
        u.solver_msgs.clear()
        u.cmd("go 30 steps")
        u.cmd("wait_for_solver")
        tuned = [m[0] for m in u.solver_msgs if m and m[0].startswith("SOLVER: threads:")]
        return u.cmd("calc_results"), floats(u.cmd("show_strategy r:0")), tuned, u.cmd("show_cpu_info")

    hw = os.cpu_count() or 1
    res0, s0, tuned0, cpu0 = solve(0)
    res3, s3, tuned3, _ = solve(3)
    if hw >= 4 and platform.machine().lower() not in ("arm64", "aarch64"):
        m = re.match(r"SOLVER: threads: (\d+) ", tuned0[0]) if len(tuned0) == 1 else None
        check(m is not None and int(m.group(1)) in (hw, hw // 2), f"default threads: one tuning line ({tuned0})")
        check(m is not None and f"max threads: {m.group(1)}" in cpu0, "the pool keeps the tuned count")
    check(not tuned3, "an explicit set_threads is not tuned")
    check(res0 == res3 and s0 == s3, "tuned and explicit thread counts give identical results")
    u.cmd("set_threads 0")


def check_collapse_checkdowns(u):
    """set_collapse_checkdowns (#484): a subtree without a decision is one END_NODE on the runouts, worth the same."""
    print("[set_collapse_checkdowns: check-downs as one showdown node]")
    setup = [
        "set_range OOP AA:0.5,KK,QQ:0.25,JJ,TT,99,AK:0.75,AQ,AJ,KQ,KJ,QJ,JT,T9",
        "set_range IP AA,KK,QQ,JJ,TT,99,88,AK,AQ:0.5,KQ,QJ,JT",
        "set_board Kh9h4h",
        "set_pot 0 0 60",
        "set_eff_stack 200",
        "clear_lines ",
        "add_line 20 60 200",  # bets on the flop only: every line that sees a turn is checked down from there
        "add_line 0 20 60",
        "add_line 0 0",
    ]
    mb = lambda out: int(re.search(r"(\d+) MB", out).group(1))
    results = lambda: [float(l.split(": ")[1]) for l in u.cmd("calc_results").split("\n")[:5]]

    def solve(collapse, td):
        u.cmd("free_tree")
        for c in setup:
            u.cmd(c)
        check(u.cmd("set_collapse_checkdowns " + ("on" if collapse else "off")) == "set_collapse_checkdowns ok!",
              f"set_collapse_checkdowns {'on' if collapse else 'off'} accepted")
        r = {"estimate": u.cmd("estimate_schematic_tree")}
        u.cmd("build_tree")
        r["built_mb"] = mb(u.cmd("estimate_tree"))
        r["node"] = u.cmd("show_node r:0:c:c").split("\n")
        r["children"] = u.cmd("show_children r:0:c:c")
        r["start"] = results()
        u.cmd("set_accuracy 0")
        # One iteration: the strategies are still the same in both trees, so the node's EVs can be compared.
        u.cmd("go 1 steps"); u.cmd("wait_for_solver")
        r["ev"] = [floats(l) for l in u.cmd("calc_ev OOP r:0:c:c").split("\n")[:2]]
        r["ev_ip"] = [floats(l) for l in u.cmd("calc_ev IP r:0:b20:c").split("\n")[:2]]
        u.cmd("go 150 steps"); u.cmd("wait_for_solver")
        r["end"] = results()
        r["turn"] = u.cmd("show_strategy r:0:c:c:2c")
        r["lock"] = u.cmd("lock_node r:0:c:c")
        r["all"] = u.cmd("calc_results")
        r["root"] = u.cmd("show_strategy r:0")
        r["path"] = os.path.join(td, f"checkdown{int(collapse)}.cfr")
        check(u.cmd(f'dump_tree "{r["path"]}" lossless') == "dump_tree ok!", "dump_tree")
        r["version"] = u.cmd(f'show_save_version "{r["path"]}"').split("\n")[0]
        return r

    with tempfile.TemporaryDirectory() as td:
        off, on = solve(False, td), solve(True, td)
        check(u.cmd("set_collapse_checkdowns maybe").startswith("ERROR") and u.cmd("set_collapse_checkdowns").startswith("ERROR"),
              "set_collapse_checkdowns rejects a bad or missing argument")
        check(off["node"][1] == "SPLIT_NODE" and off["node"][4] == "49 children" and "r:0:c:c:2c" in off["children"],
              "off (the default): the checked-down flop deals its 49 turns, as in Pio")
        check(on["node"][1] == "END_NODE" and on["node"][4] == "0 children" and on["node"][2:4] == off["node"][2:4],
              f"on: it is one END_NODE with the same board and pot ({on['node'][1:5]})")
        check(not off["turn"].startswith("ERROR") and on["turn"].startswith("ERROR") and on["lock"].startswith("ERROR"),
              "on: the nodes inside the check-down do not exist (show_strategy on a turn, lock_node on the END_NODE)")
        check(mb(on["estimate"]) < mb(off["estimate"]) and on["built_mb"] < off["built_mb"],
              f"the estimate and the built tree are smaller ({off['built_mb']} -> {on['built_mb']} MB)")
        # Printed to 3 decimals; float32 sums in two orders differ by about 1e-6 of the value.
        near = lambda a, b: len(a) == len(b) and all(x == y or abs(x - y) <= 0.0015 + 1e-5 * abs(x) or (x != x and y != y) for x, y in zip(a, b))
        check(near(off["start"], on["start"]), f"same EVs and best responses under the starting strategies ({on['start']})")
        check(any(x == x for x in on["ev"][0]) and near(off["ev"][0], on["ev"][0]) and near(off["ev"][1], on["ev"][1]),
              "calc_ev at the collapsed node: the same EVs and matchups as the subtree it replaces")
        check(near(off["ev_ip"][0], on["ev_ip"][0]), "and after a bet and a call, for IP")
        # Solved separately the two can differ within their accuracy (a hand with a regret of exactly zero goes
        # where rounding sends it); each solve brackets OOP's value of the game between pot - IP's best
        # response and OOP's best response, and two solves of the same game have to overlap.
        pot = 60
        lo, hi = max(pot - off["end"][3], pot - on["end"][3]), min(off["end"][2], on["end"][2])
        check(lo <= hi + 0.002 and on["end"][4] < 0.05 and off["end"][4] < 0.05,
              f"both solves agree on the value of the game (OOP {off['end'][0]} / {on['end'][0]}, "
              f"exploitable for {off['end'][4]} / {on['end'][4]})")
        # Saves: version 6 marks a collapsed tree (an older binary refuses it instead of misreading it); a
        # tree without one stays the version 5 everyone reads. The save carries the setting, like union_hands.
        check(off["version"] == "5" and on["version"] == "6", f"save versions: 5 without, 6 with a collapsed tree ({off['version']}, {on['version']})")
        u.cmd("set_collapse_checkdowns off")
        check(u.cmd(f'load_tree "{on["path"]}"') == "load_tree ok!", "a collapsed save loads with the session's setting off")
        check(u.cmd("show_node r:0:c:c").split("\n")[1] == "END_NODE" and u.cmd("calc_results") == on["all"] and
              u.cmd("show_strategy r:0") == on["root"], "and is the same tree: END_NODE, identical results and strategy")
        check(u.cmd(f'load_tree "{off["path"]}"') == "load_tree ok!" and u.cmd("show_node r:0:c:c").split("\n")[1] == "SPLIT_NODE" and
              u.cmd("calc_results") == off["all"], "the plain save loads as before")
        # load_tree replaces the configuration, this setting included: what is built next follows the file.
        u.cmd("set_collapse_checkdowns on")
        u.cmd(f'load_tree "{off["path"]}"')
        u.cmd("build_tree")
        after_plain = u.cmd("show_node r:0:c:c").split("\n")[1]
        u.cmd(f'load_tree "{on["path"]}"')
        u.cmd("build_tree")
        check(after_plain == "SPLIT_NODE" and u.cmd("show_node r:0:c:c").split("\n")[1] == "END_NODE",
              "load_tree sets the setting from the file: a tree built after a plain save is plain, after a collapsed one collapsed")
        # eliminate_path refuses a check that closes the round and takes one that does not; which it is
        # comes from the action tree, so a check answered by a forced check is taken in both trees.
        answers = []
        for flag in ("off", "on"):
            u.cmd("free_tree")
            for c in setup[:5] + ["clear_lines", "add_line 30 30 90", "add_line 0 30", "add_line 30 90", "add_line 0 0 0 60",
                                  "set_collapse_checkdowns " + flag, "build_tree"]:
                u.cmd(c)
            u.cmd("go 5 steps"); u.cmd("wait_for_solver")
            answers.append((u.cmd("show_node r:0:b30:c:2c:c").split("\n")[1], u.cmd("eliminate_path r:0:b30:c:2c:c"),
                            u.cmd("eliminate_path r:0:c:c")))
        check(answers[0][0] == "IP_DEC" and answers[1][0] == "END_NODE" and answers[0][1:] == answers[1][1:] and
              answers[0][1] == "eliminate_path ok!" and answers[0][2].startswith("ERROR"),
              f"eliminate_path answers the same in a collapsed tree ({answers[1][1:]})")
        # Nothing to collapse: the setting changes nothing, the save included.
        u.cmd("free_tree")
        river = ["set_board Kh9h4h2c7d", "clear_lines", "add_line 20 60 200", "add_line 0 20 60", "add_line 0 0"]
        outs = []
        for flag in ("off", "on"):
            for c in river:
                u.cmd(c)
            u.cmd("set_collapse_checkdowns " + flag)
            u.cmd("build_tree")
            u.cmd("go 50 steps"); u.cmd("wait_for_solver")
            path = os.path.join(td, f"river_{flag}.cfr")
            u.cmd(f'dump_tree "{path}" lossless')
            outs.append((u.cmd("calc_results"), u.cmd("show_strategy r:0"), u.cmd("show_tree_info"), u.cmd(f'show_save_version "{path}"')))
        check(outs[0] == outs[1] and outs[1][3].split("\n")[0] == "5",
              "a tree without a check-down is identical with the setting on, and its save stays version 5")

    # Preflop: the flops under an exit whose schematic has no bets (or bets on the flop only) are where the
    # memory goes; collapsed, each is one node (or a few).
    def preflop(collapse):
        u.cmd("free_tree")
        for c in ("set_range OOP 22+,A2s+,K9s+,ATo+,KJo+", "set_range IP 22+,A2s+,K5s+,A2o+,K9o+", "set_pot 10 5 0",
                  "set_eff_stack 1000", "set_collapse_checkdowns " + ("on" if collapse else "off"), "clear_preflop_lines",
                  "add_preflop_line 25 25", "add_preflop_line 25 100 100", "add_preflop_line 10 10"):
            u.cmd(c)
        u.cmd("build_preflop_tree")
        u.cmd("reset_subset")
        u.cmd("add_to_subset 1 As Ks Qs")
        u.cmd("add_to_subset 2 9h 6d 2c")
        for c in ("set_board AsKsQs", "set_pot 25 25 0", "set_eff_stack 1000", "clear_lines", "add_line 25 50 50", "add_line 50 125"):
            u.cmd(c)
        u.cmd("add_schematic_tree r:0:b25:c")  # flop bets, then checked down
        for c in ("set_pot 100 100 0", "set_eff_stack 1000", "clear_lines", "add_line 100 100"):
            u.cmd(c)
        u.cmd("add_schematic_tree r:0:b25:b100:c")  # no postflop bets at all
        u.cmd("add_all_flops")
        r = {"mb": mb(u.cmd("estimate_tree")), "start": results(),
             "flop": u.cmd("show_node r:0:b25:b100:c:AsKsQs").split("\n")[1],
             "turn": u.cmd("show_node r:0:b25:c:AsKsQs:c:c").split("\n")[1]}
        u.cmd("set_accuracy 0")
        u.cmd("go 1 steps"); u.cmd("wait_for_solver")
        r["ev"] = floats(u.cmd("calc_ev OOP r:0:b25:c:9h6d2c:c:c").split("\n")[0])
        r["after"] = results()
        return r

    p_off, p_on = preflop(False), preflop(True)
    check((p_off["flop"], p_off["turn"]) == ("OOP_DEC", "SPLIT_NODE") and (p_on["flop"], p_on["turn"]) == ("END_NODE", "END_NODE"),
          f"preflop tree: a flop without bets and a checked flop are END_NODEs ({p_on['flop']}, {p_on['turn']})")
    check(p_on["mb"] < p_off["mb"], f"and the tree is smaller ({p_off['mb']} -> {p_on['mb']} MB)")
    check(near(p_off["start"], p_on["start"]) and near(p_off["after"], p_on["after"]) and near(p_off["ev"], p_on["ev"]) and
          any(x == x and x != 0 for x in p_on["ev"]), f"with the same values ({p_on['start']}, after an iteration {p_on['after']})")
    u.cmd("set_collapse_checkdowns off")
    u.cmd("reset_subset")
    u.cmd("free_tree")


def check_outcome_tables(u):
    """set_outcome_tables (#496): the tables of a preflop tree's runout sets cost memory with wide ranges and
    none with narrow ones, a solve has the same values with them and without, and the setting decides the
    tree that is built and the tree a save is loaded into (read from the tree in memory: `estimate_tree`
    builds one of its own)."""
    print("[set_outcome_tables: outcome tables of a preflop tree's runouts]")
    mb = lambda out: int(re.search(r"(\d+) MB", out).group(1))
    results = lambda: [float(l.split(": ")[1]) for l in u.cmd("calc_results").split("\n")[:5]]
    near = lambda a, b: len(a) == len(b) and all(abs(x - y) <= 0.0015 + 1e-5 * abs(x) for x, y in zip(a, b))
    every = "22+,A2s+,K2s+,Q2s+,J2s+,T2s+,92s+,82s+,72s+,62s+,52s+,42s+,32s,A2o+,K2o+,Q2o+,J2o+,T2o+,92o+,82o+,72o+,62o+,52o+,42o+,32o"

    def in_memory():  # (MB of the tree in memory, MB available)
        m = re.search(r"Memory needed: (\d+) MB; available: (\d+) MB", u.cmd("estimate_rebuild_tree"))
        return (int(m.group(1)), int(m.group(2))) if m else (-1, -1)

    def tree(mode, hands, steps=0, save=None):
        u.cmd("free_tree")
        check(u.cmd("set_outcome_tables " + mode) == "set_outcome_tables ok!", f"set_outcome_tables {mode} accepted")
        for c in ("set_range OOP " + hands, "set_range IP " + hands, "set_pot 10 5 0", "set_eff_stack 1000",
                  "set_collapse_checkdowns on", "clear_preflop_lines", "add_preflop_line 25 25", "add_preflop_line 1000 1000",
                  "build_preflop_tree", "reset_subset", "add_to_subset 1 Qs 4h 2s", "add_to_subset 1 7s 7h 3d",
                  "set_board Qs4h2s", "set_pot 25 25 0", "set_eff_stack 1000", "clear_lines",
                  # bets on the flop and the turn: all-ins and check-downs from both streets
                  "add_line 25 50 50 100", "add_line 25 25 50 1000", "add_line 25 1000", "add_schematic_tree r:0:b25:c"):
            u.cmd(c)
        r = {"mb": mb(u.cmd("estimate_tree"))}
        if steps:
            u.cmd("add_all_flops")
            r["built"], r["free"] = in_memory()
            u.cmd("set_accuracy 0")
            u.cmd(f"go {steps} steps"); u.cmd("wait_for_solver")
            r["after"] = results()
            if save:
                r["saved"] = u.cmd(f'dump_tree "{save}"')
        return r

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "tables.cfr")
        wide = {m: tree(m, every, 3, path if m == "fast" else None) for m in ("small", "fast", "auto")}
        loaded = {}
        for m in ("small", "fast", "auto"):
            u.cmd("free_tree")
            u.cmd("set_outcome_tables " + m)
            said = u.cmd(f'load_tree "{path}" full')
            loaded[m] = {"ok": said, "built": in_memory()[0], "free": in_memory()[1],
                         "after": results() if said == "load_tree ok!" else []}
    check(wide["small"]["built"] == wide["small"]["mb"] and wide["fast"]["built"] == wide["fast"]["mb"],
          f"the tree in memory is the one asked for (small {wide['small']['built']} MB, fast {wide['fast']['built']} MB)")
    # auto: the tree with tables where it fits in nine tenths of the memory available. Which that is
    # depends on the machine, so the test says which only where there is no doubt (twice the room, or none).
    room = wide["auto"]["free"] + wide["auto"]["built"]
    if room >= 2 * wide["fast"]["mb"]:
        check(wide["auto"]["built"] == wide["fast"]["mb"], f"auto with room ({room} MB) builds the tree with the tables ({wide['auto']['built']} MB)")
    elif room * 9 // 10 < wide["small"]["mb"]:
        check(wide["auto"]["built"] == wide["small"]["mb"], f"auto without room ({room} MB) builds the smallest tree")
    else:
        print(f"  (auto built {wide['auto']['built']} MB with {room} MB of room: too close to say which it had to be)")
    check(wide["fast"]["saved"] == "dump_tree ok!" and loaded["small"]["ok"] == loaded["fast"]["ok"] == "load_tree ok!" and
          loaded["small"]["built"] > 0 and
          abs((loaded["fast"]["built"] - loaded["small"]["built"]) - (wide["fast"]["mb"] - wide["small"]["mb"])) <= 1,
          f"a save is loaded into the tree the setting asks for (small {loaded['small']['built']} MB, fast {loaded['fast']['built']} MB: "
          f"the tables' {wide['fast']['mb'] - wide['small']['mb']} MB apart)")
    # a load under auto, by the same rule as the build above
    room = loaded["auto"]["free"] + loaded["auto"]["built"]
    if loaded["auto"]["ok"] != "load_tree ok!":
        check(False, f"a save is loaded under auto ({loaded['auto']['ok']})")
    elif room >= 2 * loaded["fast"]["built"]:
        check(loaded["auto"]["built"] == loaded["fast"]["built"] > loaded["small"]["built"] and
              near(loaded["auto"]["after"], loaded["fast"]["after"]),
              f"auto with room ({room} MB) loads a save into the tree with the tables ({loaded['auto']['built']} MB)")
    else:
        print(f"  (auto loaded {loaded['auto']['built']} MB with {room} MB of room: too close to say which it had to be)")
    check(len(loaded["small"]["after"]) == 5 and
          near(loaded["small"]["after"], loaded["fast"]["after"]) and all(x == x for x in loaded["small"]["after"]) and
          loaded["small"]["after"][2:] != [0.0, 0.0, 0.0],
          f"and is worth the same either way ({loaded['small']['after']})")
    check(wide["fast"]["mb"] > wide["small"]["mb"] == wide["auto"]["mb"],
          f"every hand: the tables are more memory than the boards ({wide['small']['mb']} -> {wide['fast']['mb']} MB), "
          f"and the estimate under auto is the smallest tree's")
    check(near(wide["small"]["after"], wide["fast"]["after"]) and near(wide["small"]["after"], wide["auto"]["after"]) and
          all(x == x for x in wide["fast"]["after"]) and wide["fast"]["after"][2:] != [0.0, 0.0, 0.0],
          f"three iterations end at the same values with them, without and under auto ({wide['fast']['after']})")
    narrow = {m: tree(m, "22+,A2s+,K9s+,QTs+,JTs,ATo+,KJo+") for m in ("small", "fast")}
    check(narrow["fast"]["mb"] == narrow["small"]["mb"] > 0, f"narrow ranges: the smallest tree has them already ({narrow['small']['mb']} MB)")
    check(u.cmd("set_outcome_tables on").startswith("ERROR") and u.cmd("set_outcome_tables").startswith("ERROR"),
          "set_outcome_tables rejects a bad or missing argument")
    u.cmd("set_outcome_tables auto")
    u.cmd("set_collapse_checkdowns off")
    u.cmd("reset_subset")
    u.cmd("free_tree")


def check_schematic_after_build(u):
    """#306: Pio's preflop workflow builds each schematic before attaching it (set_board, set_pot, set_eff_stack,
    lines, build_tree, add_schematic_tree), so the tree in memory is the postflop one by then. The exit is
    resolved in the preflop tree all the same; it used to fail with "incorrect path"."""
    print("[add_schematic_tree after build_tree, Pio's order]")
    for c in ("set_range OOP 22+,A2s+,K9s+,ATo+,KJo+", "set_range IP 22+,A2s+,K5s+,A2o+,K9o+", "set_pot 10 5 0",
              "set_eff_stack 1000", "clear_preflop_lines", "add_preflop_line 25 25", "add_preflop_line 25 100 100"):
        u.cmd(c)
    check(u.cmd("build_preflop_tree") == "build_preflop_tree ok!", "build_preflop_tree")
    u.cmd("reset_subset")
    u.cmd("add_to_subset 1 As Ks Qs")
    for c in ("set_board AsKsQs", "set_pot 0 0 50", "set_eff_stack 975", "clear_lines", "add_line 0 25 25"):
        u.cmd(c)
    check(u.cmd("build_tree") == "build_tree ok!", "build_tree of the schematic")
    check(u.cmd("add_schematic_tree r:0:b25:c") == "add_schematic_tree ok!", "add_schematic_tree after build_tree (#306)")
    check(u.cmd("add_schematic_tree r:0:b99:c").startswith("ERROR"), "a path that is not a preflop exit is refused")
    for c in ("set_pot 0 0 200", "set_eff_stack 900", "clear_lines", "add_line 0 100 100"):  # the 3-bet pot's exit
        u.cmd(c)
    u.cmd("build_tree")
    check(u.cmd("add_schematic_tree r:0:b25:b100:c") == "add_schematic_tree ok!", "a second schematic, also after build_tree")
    for c in ("set_pot 0 0 20", "set_eff_stack 990", "clear_lines", "add_line 0 10 10"):  # the limped pot's exit
        u.cmd(c)
    u.cmd("build_tree")
    check(u.cmd("add_schematic_tree r:0:c:c") == "add_schematic_tree ok!", "the limped pot's schematic")
    check(u.cmd("add_all_flops") == "add_all_flops ok!", "add_all_flops")
    check("r:0:b25:c:AsKsQs" in u.cmd("show_children r:0:b25:c"), "the flop hangs under the exit")
    check(u.cmd("show_node r:0:b25:c:AsKsQs").splitlines()[3] == "0 0 50 ", "with the schematic's pot")
    # Like Pio, add_all_flops accepts exits without a schematic: they stay pure preflop exits (exact equity).
    check(u.cmd("build_preflop_tree") == "build_preflop_tree ok!", "build_preflop_tree again (schematics cleared)")
    for c in ("set_pot 0 0 50", "set_eff_stack 975", "clear_lines", "add_line 25", "add_line 0 25"):
        u.cmd(c)
    check(u.cmd("add_schematic_tree r:0:b25:c") == "add_schematic_tree ok!", "one schematic only")
    check(u.cmd("add_all_flops") == "add_all_flops ok!", "add_all_flops with exits left without a schematic")
    check(u.cmd("show_node r:0:c:c").splitlines()[1] == "END_NODE" and
          "r:0:b25:c:AsKsQs" in u.cmd("show_children r:0:b25:c"), "those exits stay END_NODE; the attached one deals flops")
    res = u.cmd("calc_results")
    check("nan" not in res and "inf" not in res, "and the tree evaluates")
    u.cmd("reset_subset")
    u.cmd("free_tree")


def check_zero_sum_subset(u):
    """set_zero_sum_subset (#513): on a flop subset a pair of hands gets one weight for both players, and the two
    values add up to the dead money whatever the strategies are."""
    print("[set_zero_sum_subset: a flop subset's game made constant-sum]")
    results = lambda: [float(l.split(": ")[1]) for l in u.cmd("calc_results").split("\n")[:5]]
    near = lambda a, b: len(a) == len(b) and all(abs(x - y) <= 0.0015 + 1e-5 * abs(x) for x, y in zip(a, b))

    def build(flag, dead, late=False, schematic_dead=None):
        """Three flops of unequal weight under every exit of a small preflop tree, a bet to make on each. late: the
        switch is the other way as the preflop tree is built, and set between that and its flops."""
        u.cmd("free_tree")
        first = {"on": "off", "off": "on"}[flag] if late else flag
        for c in ([f"set_zero_sum_subset {first}"] if first else []) + [
                "set_range OOP AA,QQ,AKs,T9s,32o", "set_range IP KK,JTs,72o,A5s", f"set_pot 100 50 {dead}", "set_eff_stack 1000",
                "set_collapse_checkdowns on", "clear_preflop_lines", "add_preflop_line 250 250", "add_preflop_line 250 1000 1000",
                "add_preflop_line 100 100", "build_preflop_tree"] + ([f"set_zero_sum_subset {flag}"] if late else []) + [
                "reset_subset", "add_to_subset 30 Ks 8s 7h",
                "add_to_subset 25 Qs Jh 4d", "add_to_subset 15 9s 9h 3d", "set_board Ks8s7h"]:
            u.cmd(c)
        for line, put in (("r:0:b250:c", 250), ("r:0:c:c", 100)):
            bet = 2 * put
            pot = f"{put} {put} {dead}" if schematic_dead is None else f"0 0 {schematic_dead}"
            if schematic_dead is not None:
                put = 0
            for c in (f"set_pot {pot}", "set_eff_stack 1000", "clear_lines", f"add_line {put} {bet} 1000",
                      f"add_line {bet} 1000", f"add_schematic_tree {line}"):
                u.cmd(c)
        u.cmd("add_all_flops")
        u.cmd("set_accuracy 0")

    def points(flag, dead, late=False):
        """calc_results before any solving and after 1 and 20 more steps."""
        build(flag, dead, late)
        out = [results()]
        for steps in (1, 20):
            u.cmd(f"go {steps} steps"); u.cmd("wait_for_solver")
            out.append(results())
        return out

    away = lambda pts, dead: max(abs(r[0] + r[1] - dead) for r in pts)
    for dead in (0, 300):
        never = points("", dead) if dead == 0 else None
        check(u.cmd("set_zero_sum_subset on") == "set_zero_sum_subset ok!" and u.cmd("set_zero_sum_subset off") == "set_zero_sum_subset ok!",
              "set_zero_sum_subset on and off accepted")
        off, on = points("off", dead), points("on", dead)
        if never is not None:
            check(all(a == b for a, b in zip(never, off)), "off is what a session that never set it gets")
        # calc_results prints three decimals of each value; the engine's float sums are good for 2e-3 here
        check(away(on, dead) < 0.005, f"dead money {dead}: on, EV OOP + EV IP is the dead money before solving and after 1 and 21 "
              f"steps (to {away(on, dead):.3f})")
        check(not away(off, dead) < 0.005 and not near(off[-1], on[-1]),
              f"off, it is not (away by up to {away(off, dead):.3f}): the two are different games on these three flops")
        # the flops are built in the game the switch says as they are built: build_preflop_tree does not fix it
        for flag, same in (("on", on), ("off", off)):
            check(points(flag, dead, late=True) == same,
                  f"dead money {dead}: set {flag} between build_preflop_tree and add_all_flops, the tree is the one "
                  f"built with it {flag} from the start")
    check(u.cmd("set_zero_sum_subset maybe").startswith("ERROR") and u.cmd("set_zero_sum_subset").startswith("ERROR"),
          "set_zero_sum_subset rejects a bad or missing argument")

    # A schematic can have its own accounting. At the exit the conditional values
    # then split its pot, even after play has changed the ranges reaching it.
    build("on", 0, schematic_dead=500)
    u.cmd("go 5 steps"); u.cmd("wait_for_solver")
    def exit_value(player):
        ev, mass = [list(map(float, row.split())) for row in u.cmd(f"calc_ev {player} r:0:b250:c").splitlines()]
        return sum(v * m for v, m in zip(ev, mass) if m > 0) / sum(mass)
    paid = exit_value("OOP") + exit_value("IP")
    check(abs(paid - 500) < 0.005, f"the exit pays the attached schematic's pot ({paid:.5f})")

    # A save records it, and load_tree sets it from the file: a loaded tree goes on in the game it was solved in.
    with tempfile.TemporaryDirectory() as td:
        saved = {}
        for flag in ("on", "off"):
            pts = points(flag, 300)
            path = os.path.join(td, f"subset_{flag}.cfr")
            check(u.cmd(f'dump_tree "{path}" lossless') == "dump_tree ok!", f"dump_tree with it {flag}")
            saved[flag] = (path, pts[-1], u.cmd(f'show_save_version "{path}"').split("\n")[0])
        for flag, other in (("on", "off"), ("off", "on")):
            path, want, _ = saved[flag]
            u.cmd("free_tree")
            u.cmd(f"set_zero_sum_subset {other}")
            ok = u.cmd(f'load_tree "{path}"') == "load_tree ok!"
            got = results()
            u.cmd("go 5 steps"); u.cmd("wait_for_solver")
            later = results()
            is_on = abs(later[0] + later[1] - 300) < 0.005
            check(ok and near(got, want) and is_on == (flag == "on"),
                  f"a tree saved with it {flag} loads into a session that has it {other} with its own values, and solves on "
                  f"in its own game (sum {later[0] + later[1]:.3f} after 5 more steps)")
        check(saved["on"][2] == "7" and saved["off"][2] == "6",
              "only the new game needs a new reader, and a collapsed game with the option off stays v6")
        # Losing union_hands drops IP-only combos from OOP's EV.
        u.cmd("set_union_hands on")
        points("on", 300)
        want = u.cmd("calc_ev OOP r:0")
        path = os.path.join(td, "both.cfr")
        u.cmd(f'dump_tree "{path}" lossless')
        u.cmd("free_tree")
        u.cmd("set_union_hands off")
        u.cmd("set_zero_sum_subset off")
        loaded = u.cmd(f'load_tree "{path}"') == "load_tree ok!"
        check(loaded and u.cmd("calc_ev OOP r:0") == want and away([results()], 300) < 0.005,
              "a lossless save preserves union_hands and zero_sum_subset together")
    for c in ("set_union_hands off", "set_zero_sum_subset off", "set_collapse_checkdowns off", "reset_subset", "free_tree"):
        u.cmd(c)


def check_flop_subset_equity(u, exe):
    """#486: what a hand is worth at a preflop exit that deals a flop subset is what tools/flop_subsets.cpp says
    the subset gives (sum of weight * ahead over sum of weight * pairs, each flop standing for its suit
    class), which is the quantity the shipped files in flops/ are chosen by. Checked on a limped pot that
    is checked down, where the value is the equity."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tool = os.path.join(root, "build", "flop_subsets" + (".exe" if exe.lower().endswith(".exe") else ""))
    flops = os.path.join(root, "flops", "wsolver_10.txt")
    print("[flop subsets: the engine's preflop exits against the generator's prediction]")
    if not os.path.exists(tool):
        print("  skipped: build/flop_subsets is not built (make build/flop_subsets)")
        return
    spots = [("AKs", "QQ,JTs,72o"), ("AA", "KK"), ("72o", "32s,AKo"), ("JTs", "22,A5s,KQo")]
    out = subprocess.run([tool, "equity", flops] + [x for s in spots for x in s], capture_output=True, text=True)
    rows = [l.split() for l in out.stdout.splitlines()]
    check(out.returncode == 0 and len(rows) == len(spots), f"flop_subsets equity answers ({out.stderr.strip()[:80]})")
    if out.returncode != 0 or len(rows) != len(spots):
        return
    subset = []
    with open(flops) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line:
                cards, w = line.split(":")
                subset.append(f"add_to_subset {w} {cards[0:2]} {cards[2:4]} {cards[4:6]}")
    worst = {"off": 0.0, "on": 0.0}
    worst_exact = away = 0.0
    for (hero, villain), row in zip(spots, rows):
        through, exact = float(row[2]), float(row[3])
        away = max(away, abs(through - exact))
        for collapse in ("off", "on"):
            for c in ([f"set_collapse_checkdowns {collapse}", f"set_range OOP {villain}", f"set_range IP {hero}", "set_pot 10 5 0",
                       "set_eff_stack 1000", "clear_preflop_lines", "add_preflop_line 10 10", "build_preflop_tree", "reset_subset"] +
                      subset + ["set_board " + subset[0].split(None, 2)[2].replace(" ", ""), "set_pot 0 0 20", "set_eff_stack 990",
                                "clear_lines", "add_schematic_tree r:0:c:c", "add_all_flops"]):
                u.cmd(c)
            ev, matchups = [[float(x) for x in l.split()] for l in u.cmd("calc_ev IP r:0:c:c").split("\n")[:2]]
            got = [e / 20 for e, m in zip(ev, matchups) if m > 0]
            worst[collapse] = max([worst[collapse]] + [abs(g - through) for g in got] + ([] if got else [1.0]))
            if collapse == "off":
                eq, m2 = [[float(x) for x in l.split()] for l in u.cmd("calc_eq_node IP r:0:c:c").split("\n")[:2]]
                worst_exact = max([worst_exact] + [abs(e - exact) for e, m in zip(eq, m2) if m > 0])
    # The engine sums in single precision over the opponent's hands and the flops (differences of 1e-6
    # are seen); the bound only has to tell that from the exact equities, which are percents away.
    check(worst["off"] < 2e-5, f"a hand's value at the exit is the subset's equity (worst difference {worst['off']:.1e})")
    check(worst["on"] < 2e-5, f"and with set_collapse_checkdowns on ({worst['on']:.1e})")
    check(worst_exact < 2e-5 and away > 0.01,
          f"calc_eq_node there is the exact equity, which the generator knows too ({worst_exact:.1e}; the 10 flops are up to {away:.3f} away)")
    u.cmd("set_collapse_checkdowns off")
    u.cmd("reset_subset")
    u.cmd("free_tree")


def check_iso_symmetry(u):
    """#300: on a board with a suit symmetry (4c2d6c: hearts and spades are interchangeable), suit-swapped hands
    stay equal and EV OOP + EV IP stays the pot. With a flop all-in, rounding asymmetry used to grow into
    different strategies (KsQs 0.246 vs KhQh 1.000) and an EV sum of 60.311 on a 60 pot."""
    print("[isomorphism keeps suit-symmetric hands symmetric]")
    for c in ("set_range OOP AQo,KK,KQs", "set_range IP TT,KQo", "set_board 4c2d6c", "set_pot 0 0 60", "set_eff_stack 10",
              "clear_lines", "add_line 10", "add_line 0 10"):
        u.cmd(c)
    # 16-bit rows too (#721): their sums round stochastically, slot by slot, so an orbit's equal values could take
    # different words; Apple's CPU and GPU together solve every fresh tree in them
    for storage, what in (("auto", ""), ("on", " in 16-bit rows")):
        u.cmd("small_strats " + storage)
        u.cmd("build_tree")
        u.cmd("set_accuracy 0")
        u.cmd("go 100 steps")
        u.cmd("wait_for_solver")
        res = u.cmd("calc_results").splitlines()
        ev = float(res[0].split(": ")[1]) + float(res[1].split(": ")[1])
        check(abs(ev - 60) < 1e-3, f"EV OOP + EV IP = pot on a symmetric flop with an all-in{what} ({ev:.3f})")
        pp = u.cmd("show_strategy_pp r:0")
        row = lambda c: re.search(r"^" + c + r":\s+(.*)$", pp, re.M).group(1).split()
        check(row("KsQs") == row("KhQh") and row("KsKc") == row("KhKc"), f"suit-swapped hands get the same strategy{what}")
    u.cmd("small_strats auto")


def check_union_hands(u):
    """set_union_hands: opponent-only hands get a slot, a signed inf and _pp rows (#9)."""
    print("[set_union_hands: hands of either range]")
    # IP holds 88, OOP does not, and the board blocks none of it: exactly 6 opponent-only
    # combos for OOP. Nothing else differs between the two ranges in OOP's direction.
    setup = [
        "set_range OOP AA:0.5,KK,QQ:0.25,JJ,TT,99,AK:0.75,AQ,AJ,KQ,KJ,QJ,JT,T9",
        "set_range IP AA,KK,QQ,JJ,TT,99,88,AK,AQ:0.5,KQ,QJ,JT",
        "set_board Kh9h4h",
        "set_pot 0 0 60",
        "set_eff_stack 200",
        "clear_lines ",
        "add_line 20 20 60 60 200",
        "add_line 0 20 20 60 60",
        "add_line 0 0 40",
        "add_line 20 200",
    ]

    def solve(union):
        u.cmd("free_tree")
        for c in setup:
            u.cmd(c)
        check(u.cmd("set_union_hands " + ("on" if union else "off")) == "set_union_hands ok!",
              f"set_union_hands {'on' if union else 'off'} accepted")
        u.cmd("build_tree")
        u.cmd("set_accuracy 5")
        u.cmd("go")
        u.cmd("wait_for_solver")
        res = u.cmd("calc_results").split("\n")
        combos = lambda out: [l.split(":")[0] for l in out.split("\n") if re.match(r"^[2-9TJQKA][cdhs][2-9TJQKA][cdhs]:", l)]
        return {
            "evs": (res[0], res[1], res[4]),
            "ev_pp": combos(u.cmd("calc_ev_pp OOP r:0")),
            "ev_pp_ip": combos(u.cmd("calc_ev_pp IP r:0")),
            "ev_pp_lines": len(u.cmd("calc_ev_pp OOP r:0").rstrip("\n").split("\n")),  # #125: + a blank line
            "strat_pp": combos(u.cmd("show_strategy_pp r:0")),
            "strat": u.cmd("show_strategy r:0"),
            "deep": u.cmd("calc_ev OOP r:0:b20:b200").split("\n")[0].split(),
        }

    off, on = solve(False), solve(True)

    check(u.cmd("set_union_hands maybe").startswith("ERROR"), "set_union_hands rejects a bad argument")
    s_on, s_off = (floats(x["strat"].replace("\n", " ")) for x in (on, off))
    zeros = [i for i, v in enumerate(s_off) if v == 0]
    check(all(s_on[i] == 0 for i in zeros) and max(abs(a - b) for a, b in zip(s_on, s_off)) < 0.05,
          "show_strategy prints opponent-only hands as 0 either way, as Pio does (probe 12)")

    added = sorted(set(on["ev_pp"]) - set(off["ev_pp"]))
    check(len(off["ev_pp"]) == 142 and len(on["ev_pp"]) == 148,
          f"calc_ev_pp lists the union ({len(off['ev_pp'])} -> {len(on['ev_pp'])}, expected 142 -> 148)")
    check(added == ["8d8c", "8h8c", "8h8d", "8s8c", "8s8d", "8s8h"],
          f"the added hands are exactly the six 88 combos ({added})")
    check(len(on["strat_pp"]) == 148 and sorted(set(on["strat_pp"]) - set(off["strat_pp"])) == added,
          "show_strategy_pp lists the same opponent-only hands")

    # #61: recorded PioSOLVER 3.10.1 output on this exact tree. Pio always lists the union, for
    # both players: an "EV: <x>" header plus 148 rows, then a blank line (#125) - the "150 lines" of
    # #9. With set_union_hands on we list the same hands; only the order among equal-EV
    # (suit-isomorphic) combos may differ, which depends on last-bit float noise.
    with open(os.path.join(HERE, "data", "pio_probe2_calc_ev_pp.txt")) as f:
        blocks = [b for b in f.read().split("END\n") if b.strip()]
    pio = [[l.split(":")[0] for l in b.split("\n") if re.match(r"^[2-9TJQKA][cdhs][2-9TJQKA][cdhs]:", l)]
           for b in blocks]
    check(len(pio) == 2 and len(pio[0]) == 148 and len(pio[1]) == 148, "recorded Pio calc_ev_pp: 148 rows per player")
    check(sorted(on["ev_pp"]) == sorted(pio[0]), "calc_ev_pp OOP with union_hands lists exactly Pio's hands")
    check(sorted(on["ev_pp_ip"]) == sorted(pio[1]), "calc_ev_pp IP with union_hands lists exactly Pio's hands")
    check(on["ev_pp_lines"] == 149, f"calc_ev_pp is an EV header + 148 rows like Pio ({on['ev_pp_lines']} non-blank lines)")

    # Equilibrium must not move: the extra hands enter with reach 0.
    check(off["evs"] == on["evs"], f"equilibrium unchanged by union_hands ({off['evs']} vs {on['evs']})")

    # Deep node where OOP has 20 in and faces an all-in: the opponent-only hands have a
    # negative counterfactual value, so Pio's signed -inf rather than a bare inf.
    # Look at exactly the six 88 combos, the opponent-only hands: OOP's own hands that never
    # reach the node print their counterfactual EV instead (#247).
    order = u.cmd("show_hand_order").split()
    idx88 = [i for i, c in enumerate(order) if c[0] == "8" and c[2] == "8"]
    n_off = sorted(off["deep"][i] for i in idx88)
    n_on = sorted(on["deep"][i] for i in idx88)
    check(n_off == ["inf"] * 6, f"without union_hands the six hands print unsigned inf ({n_off[:2]}...)")
    check(n_on == ["-inf"] * 6, f"with union_hands they print -inf, the sign of their cfv ({n_on[:2]}...)")

    # #302: a save of a union-hands tree records the setting, so it loads (the hand lists, and the storage,
    # depend on it), even with the session's setting off; it used to fail with "tree shape mismatch".
    res = u.cmd("calc_results")
    strat = u.cmd("show_strategy r:0")
    with tempfile.TemporaryDirectory() as td:
        for mode in ("lossless", ""):
            path = os.path.join(td, f"union{mode}.cfr")
            check(u.cmd(f'dump_tree "{path}" {mode}'.strip()) == "dump_tree ok!", f"dump_tree {mode or 'default'} of a union-hands tree")
            u.cmd("set_union_hands off")
            check(u.cmd(f'load_tree "{path}"') == "load_tree ok!", f"a {mode or 'default'} union-hands save loads (#302)")
            if mode == "lossless":
                check(u.cmd("calc_results") == res and u.cmd("show_strategy r:0") == strat,
                      "lossless union-hands round trip: identical results and strategy")
            u.cmd("set_union_hands on")

    u.cmd("set_union_hands off")
    u.cmd("free_tree")


def check_force_line(u):
    """force_line keeps only the lines the forced one is a prefix of; the line must exist (Pio 3.10.1,
    probe 11 and the cases below, each run on Pio with the same children)."""
    print("[force_line]")
    u.cmd("set_range OOP AA,KK,QQ,77,44,22,AK,AQ,KQ,QJs,JTs,T9s,98s,65s,A5s")
    u.cmd("set_range IP AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s")
    u.cmd("set_board KhQs7d4c2s")
    u.cmd("set_pot 0 0 100")
    u.cmd("set_eff_stack 200")

    def kids(node):
        return " ".join(sorted(i.rsplit(":", 1)[1] for i in re.findall(r"^(r:\S+)$", u.cmd("show_children " + node), re.M)))

    def tree(forces, lines=("0 50", "0 50 150", "75")):
        u.cmd("free_tree")
        u.cmd("clear_lines")
        for l in lines:
            u.cmd("add_line " + l)
        out = [u.cmd("force_line " + f) for f in forces]
        check(u.cmd("build_tree") == "build_tree ok!", f"build_tree after force_line {forces}")
        return out

    tree([])
    check(kids("r:0") == "b75 c" and kids("r:0:c:b50") == "b150 c f", "no force: the whole tree")
    tree(["0 50"])
    check(kids("r:0") == "c" and kids("r:0:c") == "b50" and kids("r:0:c:b50") == "b150 c f",
          "force_line 0 50: only that path down to it, everything below it")
    tree(["0 50 150"])
    check(kids("r:0:c:b50") == "b150" and kids("r:0:c:b50:b150") == "c f", "force_line 0 50 150")
    out = tree(["0", "0 50 50"])
    check(out == ["force_line ok!"] * 2 and kids("r:0:c") == "b50" and kids("r:0:c:b50") == "c",
          "an implicit call can be forced, and a longer force applies below a shorter one")
    out = tree(["0 50 150 200", "0 50", "75"])
    check(out == ["ERROR: force_line Specified line doesn't exists.", "force_line ok!",
                  "ERROR: force_line Specified line doesn't exists."],
          f"a line the tree lacks, or one an earlier force removed, is refused ({out})")
    check(kids("r:0") == "c" and kids("r:0:c:b50") == "b150 c f", "a refused force changes nothing")

    # remove_line acts at once on the live tree, like Pio (same responses and children on 3.10.1)
    u.cmd("free_tree")
    u.cmd("clear_lines")
    for l in ("0 50", "0 50 150", "75"):
        u.cmd("add_line " + l)
    err = "ERROR: remove_line Can't remove the line (it doesn't exist or is the last child)"
    out = [u.cmd("remove_line " + l) for l in ("0 60", "0 50 0", "0 50 0", "0 50 150", "0 50 150")]
    check(out == [err, "remove_line ok!", err, "remove_line ok!", err],
          f"remove_line: a missing line, or one already removed, is refused ({out})")
    u.cmd("build_tree")
    check(kids("r:0:c") == "b50 c" and kids("r:0:c:b50") == "c", "the fold and the raise are gone")
    check(u.cmd("remove_line 0 50 50").startswith("ERROR"), "the last child can't be removed")
    # a bad line kept by add_line (Incorrect bet size) leaves no buildable tree: remove_line still
    # refuses a line on no added line, and can take the bad one out (#257)
    u.cmd("free_tree")
    u.cmd("clear_lines")
    bad = [u.cmd("add_line " + l) for l in ("0 50", "75 30")]
    check(bad[1] == "ERROR: add_line Incorrect bet size.", f"a raise below the bet is kept with an error ({bad})")
    out = [u.cmd("remove_line " + l) for l in ("0 60", "0 50 0", "75 30")]
    check(out == [err, "remove_line ok!", "remove_line ok!"],
          f"remove_line with a bad line pending: on an added line, or its implicit fold ({out})")
    check(u.cmd("build_tree") == "build_tree ok!" and kids("r:0") == "c" and kids("r:0:c:b50") == "c",
          "the bad line removed, the tree builds, without the fold")
    u.cmd("free_tree")
    u.cmd("clear_lines")
    out = [u.cmd(c) for c in ("add_line 0 50", "add_line 75 30", "force_line 0 50 50", "force_line 0 60")]
    check(out[2:] == ["force_line ok!", "ERROR: force_line Specified line doesn't exists."],
          f"force_line with no tree: an implicit call on an added line, not a missing line ({out[2:]})")
    u.cmd("clear_lines")
    # removing deletes the subtree: re-adding the line brings back only its own path
    u.cmd("free_tree")
    u.cmd("clear_lines")
    for c in ("add_line 0 50", "add_line 0 50 150", "remove_line 0 50", "add_line 0 50"):
        u.cmd(c)
    u.cmd("build_tree")
    check(kids("r:0:c") == "b50 c" and kids("r:0:c:b50") == "c f", "re-added after remove_line: its path, not 0 50 150")
    # a line added after force_line goes in beside the forced one
    u.cmd("free_tree")
    u.cmd("clear_lines")
    for c in ("add_line 0 50", "force_line 0 50", "add_line 75"):
        u.cmd(c)
    u.cmd("build_tree")
    check(kids("r:0") == "b75 c" and kids("r:0:c") == "b50", "add_line after force_line is added beside it")
    u.cmd("free_tree")
    u.cmd("clear_lines")


def check_global_freq(u):
    """calc_global_freq counts the dealt cards' card removal, as Pio (probe 13: an unsolved tree, so both
    solvers hold the same uniform strategies)."""
    print("[calc_global_freq: card removal of the dealt cards]")
    for c in ("set_range OOP AA:0.5,KK,QQ:0.25,JJ,TT,99,AK:0.75,AQ,AJ,KQ,KJ,QJ,JT,T9",
              "set_range IP AA,KK,QQ,JJ,TT,99,88,AK,AQ:0.5,KQ,QJ,JT", "set_board Kh9h4h", "set_pot 0 0 60",
              "set_eff_stack 200", "clear_lines", "add_line 20 20 60 60 200", "add_line 0 20 20 60 60",
              "add_line 0 0 40", "add_line 20 200", "build_tree"):
        u.cmd(c)
    g1 = float(u.cmd("calc_global_freq r:0:c:c:2c:c"))
    g2 = float(u.cmd("calc_global_freq r:0:b20:c:As:c:c:3d"))
    check(abs(g1 - 0.125) < 1e-6, f"a 2c turn blocks nothing: 1/8 from the strategies, Pio 0.125 ({g1})")
    check(abs(g2 - 0.0692357495) < 1e-5, f"an As turn blocks AA/AK/AQ/AJ combos: Pio 0.0692357495 ({g2})")
    u.cmd("free_tree")


def check_scripts(u):
    """load_script(_silent), skip_if_done, LABEL: and stdoutredi as Pio 3.10.1 answers them (#251)."""
    print("[load_script / load_script_silent / skip_if_done / stdoutredi]")
    td = tempfile.mkdtemp(prefix="wsolver-scripts-")
    s2 = os.path.join(td, "s2.txt")
    with open(s2, "w") as f:
        f.write("is_ready\nset_eff_stack 11\nLABEL: a\nshow_node r\nset_eff_stack 22\nis_ready\n")
    u.cmd("free_tree")
    u.send_raw("load_script " + s2)
    got = [u.read_response() for _ in range(5)]
    check(got == ["is_ready ok!", "set_eff_stack ok!", "", "ERROR: show_node missing/incorrect tree", "load_script ok!"],
          f"load_script: each line answers, LABEL: answers empty, the first ERROR ends it, then its ok ({got})")
    got = u.cmd("load_script_silent " + s2)
    check(got == "is_ready ok!\nset_eff_stack ok!\nERROR: show_node missing/incorrect tree\nload_script_silent ok!",
          f"load_script_silent: the same answers without end strings, in one response ({got!r})")
    s5, s6 = os.path.join(td, "s5.txt"), os.path.join(td, "s6.txt")
    with open(s6, "w") as f:
        f.write("set_eff_stack 7\n")
    with open(s5, "w") as f:
        f.write(f"is_ready\nload_script {s6}\nis_ready\n")
    got = u.cmd("load_script_silent " + s5)
    check(got == "is_ready ok!\nset_eff_stack ok!\nload_script ok!\nis_ready ok!\nload_script_silent ok!",
          f"a script nested in load_script_silent is silent too: one response ({got!r})")
    got = u.cmd("is_ready")
    check(got == "is_ready ok!", f"the next command's answer is its own ({got!r})")
    s7, s8 = os.path.join(td, "s7.txt"), os.path.join(td, "s8.txt")
    with open(s7, "w") as f:
        f.write("show_node r\nset_eff_stack 9\n")
    with open(s8, "w") as f:
        f.write(f"load_script {s7}\nis_ready\n")
    u.cmd("free_tree")
    u.send_raw("load_script " + s8)
    got = [u.read_response() for _ in range(4)]
    check(got == ["ERROR: show_node missing/incorrect tree", "load_script ok!", "is_ready ok!", "load_script ok!"],
          f"an ERROR in a nested script ends only that one; the outer goes on ({got})")
    check(u.cmd("is_ready") == "is_ready ok!", "and the stream is in step after it")
    s4 = os.path.join(td, "s4.txt")
    with open(s4, "w") as f:
        f.write(f"skip_if_done {s4} here\nis_ready\nLABEL: here\nset_eff_stack 5\n")
    u.send_raw("load_script " + s4)
    got = [u.read_response() for _ in range(4)]
    check(got == ["skip_if_done ok!", "", "set_eff_stack ok!", "load_script ok!"],
          f"skip_if_done skips to the label, which answers empty ({got})")
    nope = os.path.join(td, "nope.txt")
    check(u.cmd("load_script " + nope) == f"ERROR: load_script couldn't open {nope}: No such file or directory",
          "a missing script: Pio's message")
    out = os.path.join(td, "out.txt")
    u.send_raw("stdoutredi " + out)
    u.send_raw("is_ready")
    check(u.cmd("stdoutback") == "stdoutback ok!", "stdoutback answers on stdout")
    with open(out) as f:
        text = f.read()
    check(text == "stdoutredi ok!\nEND\nis_ready ok!\nEND\n", f"stdoutredi answers into the file, like Pio ({text!r})")


def check_small_commands(u):
    """#410: the commands no test used: stdoutredi_append, set_compression_level, show_avg_delay, change_step,
    deactivate, show_build_version, and the two removed rebuild_forgotten_streets commands."""
    print("[commands no other check uses]")
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "append.txt")
        for _ in range(2):  # appends: the second redirect keeps the first's answers
            u.send_raw("stdoutredi_append " + out)
            u.send_raw("is_ready")
            check(u.cmd("stdoutback") == "stdoutback ok!", "stdoutback after stdoutredi_append")
        with open(out) as f:
            text = f.read()
        once = "stdoutredi_append ok!\nEND\nis_ready ok!\nEND\n"
        check(text == once * 2, f"stdoutredi_append appends its answers to the file ({text!r})")

        set_small_tree(u)
        u.cmd("build_tree")
        u.cmd("set_accuracy 0")
        u.cmd("go 50 steps")
        u.cmd("wait_for_solver")
        res = u.cmd("calc_results")
        level = re.search(r"compression_level \(1-21\): (\d+)", u.cmd("show_settings")).group(1)
        size = {}
        for lvl in (1, 21):
            check(u.cmd(f"set_compression_level {lvl}") == "set_compression_level ok!", f"set_compression_level {lvl}")
            path = os.path.join(td, f"c{lvl}.cfr")
            check(u.cmd(f'dump_tree "{path}"') == "dump_tree ok!", f"dump_tree at compression level {lvl}")
            size[lvl] = os.path.getsize(path)
        for lvl in (1, 21):
            u.cmd(f'load_tree "{os.path.join(td, f"c{lvl}.cfr")}"')
            check(u.cmd("calc_results") == res, f"the level-{lvl} save loads back to the same results")
        check(size[21] <= size[1], f"level 21 compresses at least as well as level 1 ({size[21]} vs {size[1]} bytes)")
        check(all(u.cmd(f"set_compression_level {v}").startswith("ERROR") for v in ("0", "22", "x")),
              "compression levels outside 1..21 are refused")
        u.cmd(f"set_compression_level {level}")  # as it was (11 by default), for the checks after this one
        u.cmd("free_tree")
    check(u.cmd("set_avg_delay 7") == "set_avg_delay ok!" and u.cmd("show_avg_delay") == "7",
          "show_avg_delay shows set_avg_delay")
    u.cmd("set_avg_delay 32")
    step = u.cmd("show_step")
    check(u.cmd("change_step 0.25") == "change_step ok!" and u.cmd("show_step") == "0.250000",
          "change_step is stored and shown")
    u.cmd("change_step " + step)
    check(u.cmd("deactivate") == "Deactivation successful!", "deactivate is an acknowledged no-op")
    check(re.fullmatch(r"\d+\.\d+\.\d+ \(.+\)", u.cmd("show_build_version")) is not None,
          "show_build_version gives the version and build date")
    for c in ("rebuild_forgotten_streets", "estimate_rebuild_forgotten_streets"):
        check(u.cmd(c) == f"ERROR: {c} removed in UPI 3.10; use rebuild_tree", f"{c}: the removed-command error")


def check_go_partial(u):
    """go_partial (#153): asynchronous subtree solves, like `go` but below a node."""
    print("[go_partial: asynchronous subtree solving]")
    set_small_tree(u)
    check(u.cmd("build_tree") == "build_tree ok!", "build_tree for go_partial")
    u.cmd("set_accuracy 0")
    u.cmd("go 200 steps")
    u.cmd("wait_for_solver")
    root_strat = u.cmd("show_strategy r:0")
    child_strat = u.cmd("show_strategy r:0:c")

    # A step-limited subtree solve: progress blocks are marked, DCFR clock restarts,
    # strategies at and below the node change, everything above is bit-identical.
    u.solver_msgs.clear()
    u.cmd("set_info_freq 10")
    check(u.cmd("go_partial r:0:c 100 steps") == "go_partial ok!", "go_partial returns immediately")
    u.cmd("wait_for_solver")
    blocks = [b for b in u.solver_msgs if b and b[0].startswith("partial: ")]
    check(blocks and all(b[0] == "partial: r:0:c" for b in blocks), f"progress blocks marked partial: r:0:c ({len(blocks)})")
    text = "\n".join(blocks[-1]) if blocks else ""
    check("Exploitable for:" in text and "EV OOP:" in text, "partial block has the stats block")
    check(any(b and b[0].startswith("SOLVER: stopped (required number of steps done") for b in u.solver_msgs),
          "stopped (required number of steps done)")
    check(u.cmd("show_strategy r:0") == root_strat, "strategy above the node is untouched")
    check(u.cmd("show_strategy r:0:c") != child_strat, "the subtree's strategy changed")

    # An accuracy-driven subtree solve stops on the subtree exploitability target.
    u.solver_msgs.clear()
    u.cmd("set_accuracy 0.02")
    check(u.cmd("go_partial r:0:c") == "go_partial ok!", "go_partial with an accuracy target")
    u.cmd("wait_for_solver")
    blocks = [b for b in u.solver_msgs if b and b[0].startswith("partial: ")]
    m = re.search(r"Exploitable for: ([-\d.eE+]+)", "\n".join(blocks[-1])) if blocks else None
    # the check runs at the report that crossed the target: printed value can round up by 0.0005
    check(m is not None and float(m.group(1)) <= 0.0205, f"stops at the target ({m and m.group(1)} <= 0.02)")
    check(any(b and b[0].startswith("SOLVER: stopped (required accuracy reached") for b in u.solver_msgs),
          "stopped (required accuracy reached)")
    check(u.cmd("show_strategy r:0") == root_strat, "strategy above the node still untouched")

    # A pending hold (the viewer's browse lease) must not park a subtree solve it never saw start
    # (#241 review): every way a solve starts drops the hold, as go does.
    check(u.cmd("hold") == "hold ok!", "hold with no solve running")
    u.solver_msgs.clear()
    check(u.cmd("go_partial r:0:c 20 steps") == "go_partial ok!", "go_partial after a hold")
    stopped = lambda: any(b and b[0].startswith("SOLVER: stopped") for b in list(u.solver_msgs))
    deadline = time.time() + 20   # no wait_for_solver here: it would drop the hold itself
    while time.time() < deadline and not stopped():
        u.cmd("echo x")   # the harness collects SOLVER: messages while it reads a response
        time.sleep(0.02)
    check(stopped(), "go_partial runs although a hold was pending")
    u.cmd("wait_for_solver")

    check(u.cmd("go_partial").startswith("ERROR"), "go_partial needs an argument")
    check(u.cmd("go_partial r:0:bogus").startswith("ERROR"), "go_partial on a bad node errors")
    check(u.cmd("go_partial r:0:c 2 eons").startswith("ERROR"), "go_partial on a bad unit errors")
    u.cmd("free_tree")


def check_go_limits_and_errors(u):
    """Pio 3.10 behavior, probed black-box: go limits below one iteration still run one, the unit is
    required, timed stops say "timeout reached", bad players say "incorrect player", and a load_tree
    that cannot open its file drops the current tree."""
    print("[go limits, player errors, failed load_tree]")
    set_small_tree(u)
    check(u.cmd("build_tree") == "build_tree ok!", "build_tree")
    u.cmd("set_accuracy 0")

    def run(cmd):
        before = int(u.cmd("show_iters"))
        u.solver_msgs.clear()
        resp = u.cmd(cmd)
        u.cmd("wait_for_solver")
        stops = [b[0] for b in u.solver_msgs if b and b[0].startswith("SOLVER: stopped")]
        return resp, int(u.cmd("show_iters")) - before, stops

    for cmd, why in (("go 0 steps", "required number of steps done"), ("go -5 steps", "required number of steps done"),
                     ("go 1.7 steps", "required number of steps done"), ("go 0 seconds", "timeout reached")):
        resp, n, stops = run(cmd)
        check(resp == "go ok!" and n == 1 and stops == [f"SOLVER: stopped ({why})"],
              f"{cmd}: one iteration, stopped ({why}) [{resp!r}, {n}, {stops}]")
    resp, n, _ = run("go 3")
    check(resp == "ERROR: go incorrect or missing argument" and n == 0, "go without a unit errors (Pio)")
    for cmd in ("calc_ev XYZ r:0", "show_range XYZ", "set_range XYZ 0.5", "calc_eq XYZ", "show_nuts XYZ"):
        name = cmd.split()[0]
        check(u.cmd(cmd) == f"ERROR: {name} incorrect player", f"{cmd}: incorrect player")
    check(u.cmd("set_first_iteration_player XYZ") == "ERROR: set_first_iteration_player incorrect or missing argument",
          "set_first_iteration_player keeps the generic error (Pio)")
    missing = os.path.join(tempfile.gettempdir(), "wsolver_no_such_dir", "x.cfr")
    r = u.cmd("load_tree " + missing)
    check(r.startswith(f"ERROR: load_tree couldn't open {missing}: "), f"load_tree error text ({r})")
    check(u.cmd("is_tree_present") == "false", "a failed load_tree drops the current tree (Pio)")
    u.cmd("set_accuracy 0.005")


def check_near_target_report(exe):
    u = Upi(exe)
    try:
        algorithms = ["v4_large"]
        if "v4_gpu," in u.cmd("list_algorithms"):
            algorithms.append("v4_gpu")
        for algorithm in algorithms:
            u.solver_msgs.clear()
            for cmd in ("set_algorithm " + algorithm, "set_threads 1", "set_board Ah3cQd7s2d",
                        "set_pot 0 0 100", "set_eff_stack 300", "set_range OOP KK,JJ,87s,AKs",
                        "set_range IP QQ,TT,AQs,KQs", "clear_lines", "add_line 50", "add_line 0 75",
                        "build_tree", "set_info_freq auto", "set_accuracy 2.46", "go", "wait_for_solver"):
                answer = u.cmd(cmd)
                assert not answer.startswith("ERROR"), (cmd, answer)
            gap = float(u.cmd("explo_partial r:0"))
            iterations = int(u.cmd("show_iters"))
            if algorithm == "v4_gpu":
                check(["SOLVER: device gpu"] in u.solver_msgs, "GPU ran the near-target solve")
            check(iterations == 11 and 2.32 < gap < 2.34,
                  f"{algorithm} stops on the first crossing ({iterations} iterations, {gap:.6f} chips)")
    finally:
        u.close()


def check_info_freq_auto(u):
    """set_info_freq auto: adaptive report schedule; stops on the target with fewer checks."""
    print("[set_info_freq auto]")
    set_small_tree(u)
    check(u.cmd("build_tree") == "build_tree ok!", "build_tree for info_freq auto")
    check(u.cmd("set_info_freq auto") == "set_info_freq ok!", "set_info_freq auto accepted")
    u.cmd("set_accuracy 0.005")
    u.solver_msgs.clear()
    u.cmd("go")
    u.cmd("wait_for_solver")
    blocks = [b for b in u.solver_msgs if b and any(l.startswith("Exploitable for:") for l in b)]
    m = re.search(r"Exploitable for: ([-\d.eE+]+)", "\n".join(blocks[-1])) if blocks else None
    check(m is not None and float(m.group(1)) <= 0.0055, f"auto stops at the target ({m and m.group(1)} <= 0.005)")
    check(any(b and b[0].startswith("SOLVER: stopped (required accuracy reached") for b in u.solver_msgs),
          "auto: stopped (required accuracy reached)")
    iters = int(u.cmd("show_iters").split()[-1])
    check(len(blocks) < max(3, iters // 10), f"auto checks less often than every 10 ({len(blocks)} reports, {iters} iterations)")
    check(u.cmd("set_info_freq auto2").startswith("ERROR"), "set_info_freq rejects other words")
    u.solver_msgs.clear()
    u.cmd("set_accuracy 0")
    u.cmd("go 30 steps")
    u.cmd("wait_for_solver")
    n_auto = len([b for b in u.solver_msgs if b and any(l.startswith("Exploitable for:") for l in b)])
    check(n_auto < 10, f"a rejected set_info_freq leaves auto on ({n_auto} reports in 30 steps)")
    u.cmd("set_info_freq 25")
    u.cmd("free_tree")


def check_tree_construction_edges(exe):
    """#371: preflop calc_eq, a decision left with no actions, chip amounts out of range, an all-zero subset."""
    print("[tree construction edges]")

    def run(lines):
        p = subprocess.run([exe], input="\n".join(lines + ["exit"]) + "\n", capture_output=True, text=True, timeout=600)
        return p.stdout

    out = run(["set_range OOP KK", "set_range IP AA", "set_pot 10 5 0", "set_eff_stack 100", "add_preflop_line 100",
               "build_preflop_tree", "calc_eq_node OOP r:0:b100:c"])
    tail = [l for l in out.splitlines() if l.strip()]
    tot = float(tail[-1]) if tail and re.fullmatch(r"[0-9.]+", tail[-1]) else None
    vals = {v for l in tail[-3:-1] for v in l.split() if v not in ("nan", "0")}
    check(tot is not None and abs(tot - 0.1805) < 0.003 and vals and all(abs(float(v) - 0.1805) < 0.003 for v in tail[-3].split()
                                                                     if v != "nan"),
          f"preflop calc_eq_node: KK vs AA is about 0.18 (got {tot}; was 0.075 from an unset board)")
    out = run(["add_line 0 50", "remove_line 0 50 50", "remove_line 0 50 0", "set_board AsKd7c2h3s",
               "set_range OOP AA,KK,QQ", "set_range IP AA,KK,JJ", "set_pot 0 0 100", "set_eff_stack 200", "build_tree"])
    check("ERROR: build_tree the removed lines leave a decision with no actions" in out,
          "build_tree refuses a decision the removed lines left without actions")
    out = run(["set_eff_stack 3000000000", "set_pot 1500000000 1500000000 0", "add_line 50 4294967346"])
    check(out.count("incorrect or missing argument") == 2 and "should be below 65535" in out,
          "chip amounts out of range are refused, not wrapped")
    # preflop lines are checked when added, like add_line (probe 20): past a fold, or past an exit with no
    # schematic, is "too long" (the prefix builds); a bet below the one faced is "Incorrect bet size."
    out = run(["set_range OOP 22+,AK", "set_range IP 22+,AK", "set_pot 10 5 0", "set_eff_stack 1000",
               "add_preflop_line 25 25", "add_preflop_line 5 25 25", "add_preflop_line 10 10 25", "add_preflop_line 25 20",
               "clear_preflop_lines", "add_preflop_line 25 25", "add_preflop_line 10 10 25", "build_preflop_tree"])
    check(out.count("ERROR: add_preflop_line Specified line is too long. Some actions were not included in the tree.") == 3,
          "add_preflop_line past a fold or past the preflop action: too long, like Pio")
    check("ERROR: add_preflop_line Incorrect bet size." in out, "add_preflop_line below the bet faced: Incorrect bet size")
    check("build_preflop_tree ok!" in out, "a preflop line past an exit with no schematic builds its prefix, like Pio")
    # strategy-edit commands (probe 21)
    out = run(["set_range OOP AA,KK,QQ,AK", "set_range IP AA,KK,QQ,JJ,AK", "set_board Td9d2c", "set_pot 0 0 60",
               "set_eff_stack 150", "add_line 0 0 30 30 30 30", "add_line 30 90", "build_tree",
               "set_incentives_node r:0 1 2", "set_incentives_node r:0:c 3", "clear_incentives r:0:c", "show_incentives r:0",
               "set_incentives_node r:0 1 2", "clear_incentives", "show_incentives r:0",
               "eliminate_path r:0:c:c", "eliminate_path r:0:c", "round_up_to OOP 0 flop"])
    check(out.count("Incentives are not used in this node!") == 2, "clear_incentives clears every incentive, like Pio")
    check("ERROR: eliminate_path incorrect path" in out and "eliminate_path ok!" in out,
          "eliminate_path: the check that closes the round is refused like a call, the opening check is not")
    check("round_up_to ok!" in out, "round_up_to 0: accepted as a no-op, like Pio")
    # estimate_tree without a preflop config needs a built tree and answers one line (probe 26)
    out = run(["set_range OOP AA,KK", "set_range IP AA,QQ", "set_pot 0 0 60", "set_eff_stack 150", "set_board Td9d2c",
               "add_line 0 30", "estimate_tree", "estimate_schematic_tree", "build_tree", "estimate_tree"])
    check("ERROR: estimate_tree missing/incorrect tree" in out and "estimated tree size (v4_large)" in out
          and re.search(r"^estimated tree size: \d+ MB$", out, re.M) is not None,
          "estimate_tree: refused before build_tree, one line after, like Pio")
    # Pio 3.10.1 needs both arguments of set_always_recalc (probe 25)
    out = run(["set_always_recalc 2", "set_always_recalc 1 500"])
    check(out.count("ERROR: set_always_recalc incorrect or missing argument") == 1 and "set_always_recalc ok!" in out,
          "set_always_recalc needs the street and the time limit, like Pio")
    # Pio 3.10.1's error paths (probe 19)
    out = run(["set_pot 10 10 5", "set_pot 3 -1 2", "show_tree_params", "set_pot 65536 0 0", "show_tree_params",
               "set_eff_stack 100", "set_eff_stack 65536", "set_eff_stack -1", "set_eff_stack abc", "set_eff_stack 65535"])
    check(out.count("pot: 3 10 5 ") == 2, "set_pot stops at the first value outside 0..65535, like Pio")
    check(out.count("ERROR: set_eff_stack Both stack sizes and the starting pot should be below 65535") == 3,
          "set_eff_stack outside 0..65535 or not a number: Pio's error")
    out = run(["build_tree", "set_board Td9d2c", "set_range OOP AA,KK", "set_range IP AA,QQ", "set_pot 0 0 60",
               "set_eff_stack 100", "build_tree", "set_icm", "show_save_version /nonexistent/dir/x.cfr"])
    check(out.count("ERROR: build_tree missing/incorrect tree") == 2, "build_tree without a board or lines: missing/incorrect tree")
    check("ERROR: set_icm missing/incorrect tree" in out, "set_icm without a tree: missing/incorrect tree")
    check("ERROR: show_save_version couldn't open /nonexistent/dir/x.cfr: No such file or directory" in out,
          "show_save_version of a missing file: Pio's couldn't open error")
    out = run(["set_board Td9d2c", "set_range OOP AA,KK", "set_range IP AA,QQ", "set_pot 0 0 60", "set_eff_stack 100",
               "add_line 0 0 30 30 30 30", "build_tree", "set_accuracy 0", "go 100000 steps", "go 3", "go 5 steps", "stop"])
    check(out.count("ERROR: go Can't do that when solver is running") == 2, "go while solving: Pio's error, before the arguments")
    out = run(["set_range OOP QQ+,AKs", "set_range IP QQ+,AKs,JTs", "set_pot 10 5 0", "set_eff_stack 100",
               "add_preflop_line 25 25", "build_preflop_tree", "add_to_subset 0 As Ks Qs", "set_board AsKsQs",
               "set_pot 0 0 50", "set_eff_stack 75", "add_line 25", "add_schematic_tree 25 25", "add_all_flops"])
    check("the flop subset's weights are all 0" in out, "add_all_flops refuses an all-zero subset")
    out = run(["set_range OOP QQ+,AKs", "set_range IP QQ+,AKs,JTs", "set_pot 10 5 0", "set_eff_stack 100",
               "add_preflop_line 25 25", "build_preflop_tree", "add_to_subset 1 As Ks Qs", "set_board AsKsQs7d",
               "set_pot 0 0 50", "set_eff_stack 75", "add_line 25", "add_schematic_tree r:0:b25:c"])
    check("ERROR: add_schematic_tree a schematic is a flop tree: set a 3-card board" in out,
          "add_schematic_tree refuses a turn board, whose lines would be read as flop lines (#396)")


def check_compact_rows(exe):
    """#239: small_strats compact (16-bit rows without the river's board-blocked hands) gives exactly what
    small_strats on gives: the same solve, strategies and EVs, lossless saves that load either way."""
    print("[small_strats compact]")
    td = tempfile.mkdtemp(prefix="wsolver-compact-")
    save = os.path.join(td, "c.cfr")

    def run(mode, extra):
        lines = ["set_end_string END", "set_threads 4",
                 "set_range OOP 22+,A2s+,K9s+,QTs+,JTs,ATo+,KJo+,76s,65s", "set_range IP 22+,A2s+,K9s+,Q9s+,J9s+,T9s,98s,ATo+,KTo+",
                 "set_board Qs8s7d", "set_pot 0 0 60", "set_eff_stack 300", "add_line 0 20 20 60 60 300",
                 "add_line 20 60 60 300", "add_line 0 0 30 30 90 300", f"small_strats {mode}", "build_tree",
                 "set_info_freq 1000"] + extra + ["exit"]
        p = subprocess.run([exe], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=600)
        blocks = [b.strip() for b in p.stdout.split("END") if b.strip()]
        return [b for b in blocks if not b.startswith(("SOLVER", "running time"))]

    solve = ["go 40 steps", "wait_for_solver", "calc_results", "show_strategy r:0:c:c:2c:c:c:4h",
             "show_strategy r:0:b20:c:Kd:c:c:2s", "calc_ev OOP r:0:c:c:2c:c:c:4h", "lock_node r:0:c:c:2c:c:c:4h",
             "go 20 steps", "wait_for_solver", "calc_results"]
    on = run("on", solve + [f'dump_tree "{save}" lossless'])
    compact = run("compact", solve)
    check(len(on) > 10 and on[:len(compact)] == compact, "small_strats compact solves exactly like small_strats on")
    reload = ["calc_results", "show_strategy r:0:b20:c:Kd:c:c:2s", "go 10 steps", "wait_for_solver", "calc_results"]
    a = run("on", [f'load_tree "{save}"'] + reload)
    b = run("compact", [f'load_tree "{save}"'] + reload)
    check(len(a) > 5 and a == b, "a lossless save loads and solves on exactly the same in compact mode")
    shutil.rmtree(td, ignore_errors=True)


def check_free_memory(exe):
    """#508: what the solver decides from the memory that is free, on any machine. WSOLVER_FREE_MB stands in
    for the figure, so both sides of each choice are reached: the storage of a postflop tree, a build
    refused, the outcome tables of a preflop tree at a build and at a load (#496), the switch of a stalled
    16-bit solve to 32-bit storage, and ICM on a preflop tree that has no showdown boards (#494)."""
    print("[choices made from the memory that is free]")
    every = "22+,A2s+,K2s+,Q2s+,J2s+,T2s+,92s+,82s+,72s+,62s+,52s+,42s+,32s,A2o+,K2o+,Q2o+,J2o+,T2o+,92o+,82o+,72o+,62o+,52o+,42o+,32o"
    roomy = 1 << 40  # the most that is taken: "with room" below is also "the margins do not wrap there"

    def run(lines, free):
        env = dict(os.environ)
        env.pop("WSOLVER_FREE_MB", None)
        if free is not None:
            env["WSOLVER_FREE_MB"] = str(free)
        # four threads: on x86, auto also takes 16-bit storage when the 32-bit tree times the threads reaches
        # 2 GB (build_from), which the 58 MB tree below would on a machine of 36 threads or more
        p = subprocess.run([exe], input="\n".join(["set_end_string END", "set_threads 4"] + lines + ["exit"]) + "\n",
                           capture_output=True, text=True, timeout=600, env=env)
        return p.stdout

    def answers(out):  # the answer of each command, the solver's own reports left out
        return [b.strip() for b in out.split("END") if b.strip() and not b.strip().startswith(("SOLVER", "running time"))]

    def needed(out):  # MB of each tree that was in memory when estimate_rebuild_tree was asked
        return [int(x) for x in re.findall(r"Memory needed: (\d+) MB", out)]

    def results(out):  # the five figures of the last calc_results
        blocks = [b for b in answers(out) if b.startswith("EV OOP")]
        return [float(l.split(": ")[1]) for l in blocks[-1].split("\n")[:5]] if blocks else []

    near = lambda a, b: len(a) == len(b) == 5 and all(abs(x - y) <= 0.0015 + 1e-5 * abs(x) for x, y in zip(a, b))
    # A tree that is said to be m MB is m MB or more and under m + 1. The whole numbers of MB free on the
    # two sides of "it fits in nine tenths of what is free" that are sure whatever the part of a MB is:
    most_without = lambda m: (m * 10 - 1) // 9  # nine tenths of it are under m MB
    least_with = lambda m: -(-(m + 1) * 10 // 9)  # nine tenths of it are m + 1 MB or more

    # the figure itself
    said = lambda v: re.findall(r"Available Phys Memory: (\d+) MB", run(["show_memory"], v))
    check(said(123) == ["123"] and said(0) == ["0"] and said("007") == ["7"] and said(roomy) == [str(roomy)],
          "WSOLVER_FREE_MB is the memory the solver takes to be free, up to 2^40 MB")
    # what is not taken leaves the machine's own figure, which moves from one call to the next: it is told
    # from a figure made of the text by being more than nothing and no more than the memory the machine has
    total = [int(x) for x in re.findall(r"Total Physical Memory: (\d+) MB", run(["show_memory"], None))]
    real = said(None)
    own = lambda v: len(said(v)) == 1 and len(total) == 1 and 0 < int(said(v)[0]) <= total[0] and said(v) != ["12"]
    check(len(real) == 1 and all(own(v) for v in ("12x", "-12", "12.5", "+12", " 12", "")),
          f"anything but digits is not taken (the machine's own figure, {real[0] if real else '?'} MB here)")
    check(all(own(v) for v in (roomy + 1, 99999999999999, 2 ** 64, 2 ** 64 + 12)),
          "nor is a figure over 2^40 MB")

    # a postflop tree: 32-bit storage with room, 16-bit when that does not fit in nine tenths, refused
    # when 16-bit does not fit either, and built all the same when the check is turned off
    post = ["set_range OOP 22+,A2s+,K9s+,QTs+,JTs,ATo+,KJo+,76s,65s", "set_range IP 22+,A2s+,K9s+,Q9s+,J9s+,T9s,98s,ATo+,KTo+",
            "set_board Qs8s7d", "set_pot 0 0 60", "set_eff_stack 300", "add_line 0 20 20 60 60 300",
            "add_line 20 60 60 300", "add_line 0 0 30 30 90 300"]
    built = lambda mode, free, pre=(): run(list(pre) + post + ["small_strats " + mode, "build_tree", "estimate_rebuild_tree"], free)
    full, small = (needed(built("off", roomy)) + [0])[0], (needed(built("on", roomy)) + [0])[0]
    check(0 < small < full and full > 20, f"the postflop tree of this test: {full} MB in 32-bit storage, {small} MB in 16-bit")
    check(needed(built("auto", roomy)) == [full], "auto with room: 32-bit storage")
    # it fits, but not in the nine tenths of the free memory that auto keeps to
    tight32, roomy32 = most_without(full), least_with(full)
    check(full + 1 < tight32 and needed(built("auto", tight32)) == [small],
          f"auto with {tight32} MB free, which the 32-bit tree fits in but not by the margin: 16-bit storage ({small} MB)")
    check(needed(built("auto", roomy32)) == [full], f"auto with {roomy32} MB free, nine tenths of which hold it: 32-bit storage")
    out = built("auto", small // 2)
    check(re.search(rf"ERROR: build_tree not enough memory: need \d+ MB \(\d+ MB compressed\), available {small // 2} MB", out) is not None
          and needed(out) == [], f"auto with {small // 2} MB free: the build is refused, with the figures")
    out = built("auto", small // 2, ["ignore_mem_check on"])
    check("build_tree ok!" in answers(out) and 0 < (needed(out) + [0])[0] <= small,
          "and goes through in 16-bit storage with ignore_mem_check on")
    # a tree is refused when it does not fit in the memory that is free, all of it: no margin there
    o_over, o_under = built("on", small + 1), built("on", small - 1)
    check(needed(o_over) == [small] and "ERROR: build_tree not enough memory" in o_under and needed(o_under) == [],
          f"the {small} MB tree is built with {small + 1} MB free and refused with {small - 1}")
    # and the tree a build replaces counts as free: with one in memory, the same build goes through
    o = run(["ignore_mem_check on"] + post + ["small_strats on", "build_tree", "ignore_mem_check off", "build_tree",
                                               "estimate_rebuild_tree"], small - 1)
    check(answers(o).count("build_tree ok!") == 2 and needed(o) == [small],
          f"with {small - 1} MB free and a tree of {small} MB in memory, which the build lets go: built")
    # a 32-bit save loaded under auto stays 32-bit where that fits (no margin either) and is 16-bit where not
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "post.cfr")
        o = run(post + ["small_strats off", "build_tree", f'dump_tree "{path}"'], roomy)
        load = lambda mode, free: run(["small_strats " + mode, f'load_tree "{path}" full', "estimate_rebuild_tree"], free)
        l32, l16 = (needed(load("off", roomy)) + [0])[0], (needed(load("on", roomy)) + [0])[0]
        check("dump_tree ok!" in answers(o) and 0 < l16 < l32 and needed(load("auto", roomy)) == [l32] and
              needed(load("auto", l32 + 1)) == [l32] and needed(load("auto", l32 - 1)) == [l16],
              f"a 32-bit save of it loaded under auto: 32-bit ({l32} MB) with {l32 + 1} MB free, 16-bit ({l16} MB) with {l32 - 1}")
        # the tree a load replaces counts as free too: the 16-bit tree in memory makes up what is short
        over = lambda free: run(["ignore_mem_check on"] + post + ["small_strats on", "build_tree", "ignore_mem_check off", "small_strats auto",
                                                                  f'load_tree "{path}" full', "estimate_rebuild_tree"], free)
        short, shorter = l32 + 1 - small, l32 - 1 - small
        # over none, not even full 16-bit rows fit in nine tenths of what is free: auto takes the compact ones
        # (#239; the same figure as l16 on a build without compact rows, #572)
        l16c = (needed(load("compact", roomy)) + [0])[0]
        o = over(short)
        check(0 < shorter and short < l32 - 1 and 0 < l16c <= l16 and answers(o).count("build_tree ok!") == 1 and
              needed(o) == [l32] and needed(load("auto", short)) == [l16c] and needed(over(shorter)) == [l16],
              f"with {short} MB free it is loaded 32-bit over a tree of {small} MB, which the load lets go, and 16-bit "
              f"over none (compact rows where the build has them: {l16c} MB); 16-bit over that tree with {shorter}")

    # a preflop tree with turn bets and every hand (check_outcome_tables' tree): the tables are more bytes
    def pre(mode, hands=every, turn=True):
        return ["set_outcome_tables " + mode, "set_range OOP " + hands, "set_range IP " + hands, "set_pot 10 5 0",
                "set_eff_stack 1000", "set_collapse_checkdowns on", "clear_preflop_lines", "add_preflop_line 25 25",
                "add_preflop_line 1000 1000", "build_preflop_tree", "reset_subset", "add_to_subset 1 Qs 4h 2s",
                "add_to_subset 1 7s 7h 3d", "set_board Qs4h2s", "set_pot 25 25 0", "set_eff_stack 1000", "clear_lines"] + (
                ["add_line 25 50 50 100", "add_line 25 25 50 1000", "add_line 25 1000"] if turn else ["add_line 25 1000", "add_line 25 25"]) + [
                "add_schematic_tree r:0:b25:c", "add_all_flops", "estimate_rebuild_tree"]

    three = ["set_accuracy 0", "go 3 steps", "wait_for_solver", "calc_results"]
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "tables.cfr")
        o_small, o_fast = run(pre("small") + three, roomy), run(pre("fast") + three + [f'dump_tree "{path}"'], roomy)
        lean, fat = (needed(o_small) + [0])[0], (needed(o_fast) + [0])[0]
        check(0 < lean < fat and fat > 20 and "dump_tree ok!" in answers(o_fast),
              f"the preflop tree of this test: {lean} MB without tables for its turn all-ins, {fat} MB with them")
        fits, tight = least_with(fat), most_without(fat)
        o_room, o_none = run(pre("auto") + three, fits), run(pre("auto") + three, tight)
        check(needed(o_room) == [fat] and needed(run(pre("auto"), roomy)) == [fat],
              f"set_outcome_tables auto with {fits} MB free, and with 2^40: the tree with the tables")
        check(fat + 1 < tight and needed(o_none) == [lean] and near(results(o_none), results(o_small)) and near(results(o_none), results(o_fast)),
              f"with {tight} MB free, which that tree fits in but not by the margin: the smallest tree, worth the same "
              f"after three iterations ({results(o_none)})")
        out = run(pre("auto"), lean // 2)
        check(re.search(rf"ERROR: add_all_flops not enough memory: need \d+ MB \(\d+ MB compressed\), available {lean // 2} MB", out)
              is not None and needed(out) == [0], f"with {lean // 2} MB free the build is refused")
        # the same choice when a save is loaded (a loaded tree is not the size of a built one: its own figures)
        load = lambda mode, free: run(["set_outcome_tables " + mode, f'load_tree "{path}" full', "estimate_rebuild_tree", "calc_results"], free)
        l_small, l_fast = load("small", roomy), load("fast", roomy)
        lean, fat = (needed(l_small) + [0])[0], (needed(l_fast) + [0])[0]
        fits, tight = least_with(fat), most_without(fat)
        l_room, l_none = load("auto", fits), load("auto", tight)
        check(0 < lean < fat and fat > 20 and "load_tree ok!" in answers(l_room) and needed(l_room) == [fat] and near(results(l_room), results(l_fast)),
              f"a save of the tree with the tables, loaded under auto with {fits} MB free: with the tables ({fat} MB)")
        check(fat + 1 < tight and "load_tree ok!" in answers(l_none) and needed(l_none) == [lean] and near(results(l_none), results(l_fast)) and
              near(results(l_none), results(l_small)),
              f"loaded with {tight} MB free: into the smallest tree ({lean} MB), worth the same ({results(l_none)})")

    # ICM on a preflop tree whose flops are valued on tables: the boards it needs are built at set_icm,
    # if they fit (the check there had no test)
    icm = [f"set_icm_point {p} {x} {y}" for p in ("OOP", "IP") for x, y in ((0, 0), (1000, 50), (2000, 100))]
    o = run(pre("auto", turn=False) + icm + ["set_icm 1000 1000", "estimate_rebuild_tree"], roomy)
    flat, boards = (needed(o) + [0, 0])[:2]
    check(answers(o).count("set_icm ok!") == 1 and 0 < flat < boards,
          f"set_icm on a preflop tree without boards builds them when they fit ({flat} -> {boards} MB)")
    # what the boards need is in the refusal (the two sizes above are not it to the MB: other parts of the tree
    # change with the boards), and a refusal is had with just enough free for the tree to be built
    refusal = r"ERROR: set_icm not enough memory: ICM values this tree's all-ins on their showdown boards, which need (\d+) MB more, available %d MB"
    m = re.search(refusal % (flat + 1), run(pre("auto", turn=False) + icm + ["set_icm 1000 1000"], flat + 1))
    need = int(m.group(1)) if m else 0
    o = run(pre("auto", turn=False) + icm + ["set_icm 1000 1000", "estimate_rebuild_tree", "ignore_mem_check on", "set_icm 1000 1000",
                                              "estimate_rebuild_tree"], need - 1)
    check(need - 1 > flat + 1 and re.search(refusal % (need - 1), o) is not None and needed(o) == [flat, flat, boards],
          f"the boards need {need} MB: with {need - 1} MB free it is refused and the tree is left as it was; with ignore_mem_check on it goes through")
    # the boards are refused when they do not fit in what is free, all of it: no margin
    o = run(pre("auto", turn=False) + icm + ["set_icm 1000 1000", "estimate_rebuild_tree"], need + 1)
    check(answers(o).count("set_icm ok!") == 1 and needed(o) == [flat, boards], f"with {need + 1} MB free: built")

    # a 16-bit solve that stops improving moves to 32-bit storage if that fits (preflop trees are 16-bit under auto)
    stall = pre("auto", "22+,A2s+,K9s+,QTs+,JTs,ATo+,KJo+", turn=False) + ["set_accuracy 0.0000001", "set_info_freq 1",
                                                                         "go 300 steps", "wait_for_solver", "calc_results"]
    o_fit, o_not = run(stall, roomy), run(["ignore_mem_check on"] + stall, 0)
    moved, stayed = "SOLVER: 16-bit storage stopped improving; switched to 32-bit storage", "SOLVER: 16-bit storage stopped improving; 32-bit storage does not fit"
    check(o_fit.count(moved) == 1 and stayed not in o_fit and len(results(o_fit)) == 5,
          "a stalled 16-bit solve with room: switched to 32-bit storage, once")
    check(o_not.count(stayed) >= 1 and moved not in o_not and len(results(o_not)) == 5 and all(x == x for x in results(o_not)),
          f"with nothing free: it says that 32-bit storage does not fit and carries on ({results(o_not)})")


def check_core_review(exe):
    """#380: 16-bit combo-locked rows hold their values; pruning periods below 2 are refused; set_mes
    plays the best response for the unlocked hands of a combo-locked node."""
    print("[solver core: locks under 16-bit, pruning period, set_mes]")
    setup = ["set_threads 4", "set_range OOP AA,KK,QQ,77,44,22,AK,AQ,KQ,QJs,JTs,T9s,98s,65s,A5s",
             "set_range IP AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s", "set_board KhQs7d4c", "set_pot 0 0 100",
             "set_eff_stack 200", "add_line 50 150 200", "add_line 0 50 150 200"]
    mask = " ".join("1" if i % 2 == 0 else "0" for i in range(1326))

    def run(lines):
        p = subprocess.run([exe], input="\n".join(["set_end_string END"] + lines + ["exit"]) + "\n",
                           capture_output=True, text=True, timeout=900)
        return [b.strip() for b in p.stdout.split("END") if b.strip()]

    # lock the even combos of r:0 at 0.3 / 0.7 under 16-bit storage, solve 300 iterations, read them back
    strat = "\n".join([" ".join(["0.3"] * 1326), " ".join(["0.7"] * 1326)])
    out = run(setup + ["small_strats on", "build_tree", f"set_strategy r:0 {strat.replace(chr(10), ' ')}",
                       f"combo_lock_node r:0 {mask}", "set_info_freq 1000", "go 300 steps", "wait_for_solver",
                       "show_range OOP r:0", "show_strategy r:0"])
    rows = [l.split() for l in out[-1].splitlines() if l.strip()]
    reach = [float(x) for x in out[-2].split()]
    dev = max(abs(float(rows[0][i]) - 0.3) for i in range(0, 1326, 2) if reach[i] > 0)
    check(dev < 0.003, f"16-bit combo-locked rows hold their value after 300 iterations (max |freq - 0.3| {dev:.5f})")
    out = run(["set_pruning on 1", "set_pruning on 0", "set_pruning on 2"])
    check(out[1:] == ["ERROR: set_pruning incorrect or missing argument"] * 2 + ["set_pruning ok!"],
          f"pruning periods below 2 are refused ({out[1:]})")
    # set_mes at a combo-locked node: unlocked hands become pure, locked ones stay
    out = run(setup + ["build_tree", "set_info_freq 1000", "go 60 steps", "wait_for_solver",
                       f"combo_lock_node r:0 {mask}", "show_strategy r:0", "set_mes OOP", "show_range OOP r:0",
                       "show_strategy r:0"])
    before = [[float(x) for x in l.split()] for l in out[-4].splitlines() if l.strip()]
    reach = [float(x) for x in out[-2].split()]
    after = [[float(x) for x in l.split()] for l in out[-1].splitlines() if l.strip()]
    unl = [i for i in range(1, 1326, 2) if reach[i] > 0]
    lck = [i for i in range(0, 1326, 2) if reach[i] > 0]
    pure = sum(1 for i in unl if max(r[i] for r in after) > 0.999)
    kept = all(abs(after[k][i] - before[k][i]) < 1e-3 for i in lck for k in range(len(after)))
    check(unl and pure == len(unl) and kept, f"set_mes: {pure}/{len(unl)} unlocked hands pure, locked kept: {kept}")


def check_mid_solve_settings(u):
    """#364: settings changed while a solve runs take effect between iterations (no data race), and a
    report frequency set mid-solve is used: before, the frequency was read once at the start, so a solve
    started with set_info_freq 0 never reported, so never stopped at its accuracy target."""
    print("[settings mid-solve]")
    set_small_tree(u)
    check(u.cmd("build_tree") == "build_tree ok!", "build_tree for mid-solve settings")
    u.cmd("set_info_freq 0")
    u.cmd("set_accuracy 0.01")
    u.solver_msgs.clear()
    check(u.cmd("go 30 seconds") == "go ok!", "go with reports off")
    time.sleep(0.3)
    for c, want in (("set_dcfr 1.3 0 4 0.5 50", "set_dcfr ok!"), ("set_avg_delay 32", "set_avg_delay ok!"),
                    ("set_pruning on 8", "set_pruning ok!"), ("set_first_iteration_player OOP",
                                                               "set_first_iteration_player ok!")):
        check(u.cmd(c) == want, f"{c} while solving")
    check(u.cmd("show_iters").strip().isdigit(), "show_iters while solving")
    check(u.cmd("set_info_freq 5") == "set_info_freq ok!", "set_info_freq 5 while solving")
    t0 = time.time()
    u.cmd("wait_for_solver")
    stopped = [b for b in u.solver_msgs if b and b[0].startswith("SOLVER: stopped")]
    check(stopped and "required accuracy reached" in stopped[-1][0] and time.time() - t0 < 25,
          f"the new report frequency is used: the solve stops at its target ({stopped[-1][0] if stopped else None})")
    u.cmd("set_info_freq 25")
    # #378: info_freq 0 reports by time (like Pio), so the target still stops the solve
    u.cmd("build_tree")
    u.cmd("set_info_freq 0")
    u.cmd("set_accuracy 0.02")
    u.solver_msgs.clear()
    t0 = time.time()
    u.cmd("go 30 seconds")
    u.cmd("wait_for_solver")
    stopped = [b for b in u.solver_msgs if b and b[0].startswith("SOLVER: stopped")]
    check(stopped and "required accuracy reached" in stopped[-1][0] and time.time() - t0 < 20,
          f"info_freq 0 still stops on the target, by time ({time.time() - t0:.1f} s, "
          f"{stopped[-1][0] if stopped else None})")
    u.cmd("set_info_freq 25")
    u.cmd("free_tree")


def check_eliminate_path(u):
    """#421, as Pio 3.10.1 (probe3 and paired probes): eliminate_path takes a bet, raise or check, not a
    call or fold; each hand's frequency goes to its best remaining action by EV; solving can bring the
    action back."""
    print("[eliminate_path]")
    for c in ("set_range OOP AA,KK,QQ,77,44,AK,AQ,KQ,QJs,JTs,T9s,98s,A5s,A4s",
              "set_range IP AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s,99,88", "set_board KhQs7d4c", "set_pot 0 0 100",
              "set_eff_stack 300", "clear_lines", "add_line 66 66 198", "add_line 66 300", "add_line 0 66 300",
              "add_line 0 0 66", "add_line 0 0 0 66", "build_tree", "set_accuracy 0", "set_info_freq 1000"):
        u.cmd(c)
    u.cmd("go 150 steps")
    u.cmd("wait_for_solver")
    rows = lambda node: [[float(x) for x in l.split()] for l in u.cmd(f"show_strategy {node}").splitlines()]
    ev = lambda node: [float(x) for x in u.cmd(f"calc_ev IP {node}").splitlines()[0].split()]
    before = rows("r:0:b66")  # IP facing the bet: raise to 300, call, fold
    ev_c, ev_f = ev("r:0:b66:c"), ev("r:0:b66:f")
    check(u.cmd("eliminate_path r:0:b66:c") == "ERROR: eliminate_path incorrect path"
          and u.cmd("eliminate_path r:0:b66:f") == "ERROR: eliminate_path incorrect path",
          "eliminate_path refuses a call or a fold, like Pio")
    check(u.cmd("eliminate_path r:0:b66:b300") == "eliminate_path ok!", "eliminate_path takes a raise")
    after = rows("r:0:b66")
    moved = [h for h in range(1326) if before[0][h] > 0.01]
    right = [h for h in moved if (after[1][h] - before[1][h] > after[2][h] - before[2][h]) == (ev_c[h] > ev_f[h])]
    to_fold = [h for h in moved if after[2][h] > before[2][h] + 0.01]
    check(moved and all(after[0][h] == 0 for h in range(1326)) and len(right) == len(moved) and to_fold,
          f"each hand's raise goes to its better remaining action by EV ({len(right)} of {len(moved)}, "
          f"{len(to_fold)} to fold)")
    u.cmd("go 100 steps")
    u.cmd("wait_for_solver")
    check(sum(rows("r:0:b66")[0]) > 1, "further solving brings the raise back (a start, not a lock)")
    u.cmd("free_tree")


def check_set_mes_persists(u):
    """#423, as Pio 3.10.1: under the default (v4) algorithms set_mes's best response persists through
    further solving, like set_strategy, so the other player exploits it; under pio_cfr it is a start."""
    print("[set_mes persists under v4, not under pio_cfr]")
    expl = {}
    for alg in ("v4_small", "pio_cfr"):
        set_small_tree(u)
        u.cmd(f"set_algorithm {alg}")
        u.cmd("build_tree")
        u.cmd("set_accuracy 0")
        u.cmd("set_info_freq 1000")
        u.cmd("go 150 steps")
        u.cmd("wait_for_solver")
        check(u.cmd("set_mes IP") == "set_mes ok!", f"set_mes IP ({alg})")
        u.cmd("go 60 steps")
        u.cmd("wait_for_solver")
        expl[alg] = float(u.cmd("calc_results").split("\n")[4].split(": ")[1])
    u.cmd("set_algorithm v4_small")
    check(expl["v4_small"] > 2.0, f"v4: IP keeps its best response, so 60 iterations later it is exploited "
                                  f"({expl['v4_small']:.3f} chips, pot 40)")
    check(expl["pio_cfr"] < 0.5, f"pio_cfr: a start, solving re-converges ({expl['pio_cfr']:.3f} chips)")
    u.cmd("free_tree")


def check_set_equal_strats_restarts(u):
    """#425, as Pio 3.10.1: set_equal_strats is a fresh start. show_iters is 0, and N iterations later the
    results are a fresh N-iteration solve's."""
    print("[set_equal_strats restarts the solve]")
    set_small_tree(u)
    u.cmd("build_tree")
    u.cmd("set_accuracy 0")
    u.cmd("set_info_freq 1000")
    u.cmd("go 40 steps")
    u.cmd("wait_for_solver")
    fresh = u.cmd("calc_results")
    u.cmd("go 80 steps")
    u.cmd("wait_for_solver")
    check(u.cmd("set_equal_strats") == "set_equal_strats ok!" and u.cmd("show_iters") == "0",
          "show_iters is 0 after set_equal_strats")
    u.cmd("go 40 steps")
    u.cmd("wait_for_solver")
    again = u.cmd("calc_results")
    check(again == fresh, f"40 iterations after it are exactly a fresh 40-iteration solve ({again!r} vs {fresh!r})")
    u.cmd("free_tree")


def check_rebuild_tree_restarts(u):
    """#427, as Pio 3.10.1: rebuild_tree restarts the regrets and the count but keeps the strategy sums: it shows
    the solved strategies until the next solve, N iterations later it is a fresh N-iteration solve, and a
    locked node's strategy is unchanged through it and further solving."""
    print("[rebuild_tree restarts the solve, keeps locks]")
    for storage in ("off", "on"):
        u.cmd(f"small_strats {storage}")
        set_small_tree(u)
        u.cmd("build_tree")
        u.cmd("set_accuracy 0")
        u.cmd("set_info_freq 1000")
        u.cmd("go 40 steps")
        u.cmd("wait_for_solver")
        fresh = u.cmd("calc_results")
        u.cmd("go 80 steps")
        u.cmd("wait_for_solver")
        solved = u.cmd("show_strategy r:0:c")
        check(u.cmd("rebuild_tree") == "rebuild_tree ok!" and u.cmd("show_iters") == "0",
              f"show_iters is 0 after rebuild_tree (small_strats {storage})")
        check(u.cmd("show_strategy r:0:c") == solved, f"until the next solve it shows the solved strategies ({storage})")
        u.cmd("go 40 steps")
        u.cmd("wait_for_solver")
        check(u.cmd("calc_results") == fresh, f"40 iterations later: a fresh 40-iteration solve ({storage})")
        u.cmd("lock_node r:0")
        locked = u.cmd("show_strategy r:0")
        u.cmd("rebuild_tree")
        u.cmd("go 30 steps")
        u.cmd("wait_for_solver")
        check("LOCKED" in u.cmd("show_node r:0") and u.cmd("show_strategy r:0") == locked,
              f"a locked node keeps its lock and its strategy through rebuild_tree and solving ({storage})")
    u.cmd("small_strats auto")
    u.cmd("free_tree")


def check_unlock_resumes(u):
    """#429, as Pio 3.10.1: lock_node holds the node's strategy while locked; after unlock_node the node
    solves on (it used to stay at the locked strategy for good: lock_node wrote it as a dominant regret)."""
    print("[unlock_node: the node solves on]")
    rows = lambda: [[float(x) for x in l.split()] for l in u.cmd("show_strategy r:0").splitlines()]
    set_small_tree(u)
    u.cmd("build_tree")
    u.cmd("set_accuracy 0")
    u.cmd("set_info_freq 1000")
    u.cmd("go 230 steps")
    u.cmd("wait_for_solver")
    free = rows()
    u.cmd("build_tree")
    u.cmd("go 30 steps")
    u.cmd("wait_for_solver")
    u.cmd("lock_node r:0")
    locked = rows()
    u.cmd("go 50 steps")
    u.cmd("wait_for_solver")
    check(rows() == locked, "a locked node keeps its strategy while solving")
    u.cmd("unlock_node r:0")
    u.cmd("go 150 steps")
    u.cmd("wait_for_solver")
    after = rows()
    dist = lambda x, y: max(abs(a - b) for ra, rb in zip(x, y) for a, b in zip(ra, rb))
    check(dist(after, locked) > 0.05 and dist(after, free) < dist(locked, free),
          f"after unlock_node it moves toward the free solve (from the lock {dist(after, locked):.3f}, "
          f"to the free solve {dist(after, free):.3f}, was {dist(locked, free):.3f})")
    u.cmd("free_tree")


def check_report_after_edit(u):
    set_small_tree(u)
    u.cmd("build_tree")
    u.cmd("set_accuracy 0")
    u.cmd("go 1 steps")
    u.cmd("wait_for_solver")
    report = next(b for b in reversed(u.solver_msgs) if b[0].startswith("running time:"))
    final = u.cmd("calc_results")
    check(final.splitlines() == report[1:], "calc_results matches all five fields of the last whole-tree report")
    with tempfile.TemporaryDirectory() as td:
        exact = os.path.join(td, "exact.cfr")
        truncated = os.path.join(td, "edited.cfr")
        u.cmd(f'dump_tree "{exact}" lossless')
        u.cmd("set_incentives_node r:0 100 100 100")
        u.cmd(f'dump_tree "{truncated}" no_rivers')
        edited = u.cmd("calc_results")
        u.cmd(f'load_tree "{truncated}"')
        check(u.cmd("calc_results") == edited and edited != final, "truncated save reports the payoff after an edit")
        u.cmd(f'load_tree "{exact}" full')
        check(u.cmd("calc_results") == final, "whole-tree report matches an independent lossless evaluation")
        u.cmd("set_incentives_node r:0 100 100 100")
        check(u.cmd("calc_results") == edited, "edited result matches a fresh evaluation of the same strategy")
        u.cmd("go 1 steps")
        u.cmd("wait_for_solver")
        whole = u.cmd("calc_results")
        u.cmd("go_partial r:0:c 5 steps")
        u.cmd("wait_for_solver")
        after_partial = u.cmd("calc_results")
        u.cmd("clear_cache")
        check(after_partial != whole and u.cmd("calc_results") == after_partial,
              "a subtree solve updates the whole-tree result even when the whole-tree iteration count stays fixed")


def check_incentives_in_results(u):
    """#439, as Pio 3.10.1: calc_results counts an incentive as payoff. With +1 on an action, EV of its player
    rises by about how often that action is taken, and exploitability is measured in that game (it used to
    be the plain game's, where an incentivised strategy looks exploitable)."""
    print("[incentives count in calc_results]")
    res = {}
    for inc in (None, "1 0 0"):  # the small tree's root: two bets and a check
        set_small_tree(u)
        u.cmd("build_tree")
        u.cmd("set_accuracy 0")
        u.cmd("set_info_freq 1000")
        if inc:
            check(u.cmd(f"set_incentives_node r:0 {inc}") == "set_incentives_node ok!", "set_incentives_node r:0 1 0 0")
        u.cmd("go 300 steps")
        u.cmd("wait_for_solver")
        r = u.cmd("calc_results").split("\n")
        rows = [[float(x) for x in l.split()] for l in u.cmd("show_strategy r:0").splitlines()]
        reach = [float(x) for x in u.cmd("show_range OOP r:0").split()]
        freq = sum(w * x for w, x in zip(reach, rows[0])) / sum(reach)
        res[inc] = (float(r[0].split(": ")[1]), float(r[4].split(": ")[1]), freq)
    (ev0, ex0, _), (ev1, ex1, f1) = res[None], res["1 0 0"]
    check(abs((ev1 - ev0) - f1) < 0.25 and ex1 < 0.2, f"EV OOP rises by about the first action's frequency "
          f"({ev1 - ev0:.3f} vs {f1:.3f}), exploitability {ex1:.3f} (pot 40)")
    u.cmd("free_tree")


def check_predictive(u):
    """#408: set_predictive (PCFR+-style matching, #71) converges and splits the pot like the default;
    bad arguments are refused, and so is switching it mid-solve."""
    print("[set_predictive]")
    set_small_tree(u)
    u.cmd("set_accuracy 0")
    u.cmd("set_info_freq 100")
    res, early = {}, {}
    for mode in ("off", "on"):
        check(u.cmd(f"set_predictive {mode}") == "set_predictive ok!", f"set_predictive {mode}")
        for steps, into in ((30, early), (300, res)):
            u.cmd("build_tree")
            u.cmd(f"go {steps} steps")
            u.cmd("wait_for_solver")
            r = u.cmd("calc_results").split("\n")
            into[mode] = [float(r[i].split(": ")[1]) for i in (0, 1, 4)]
    # it takes effect: after 30 iterations the two are on different paths (1.15 vs 1.40 after 10)
    check(early["on"] != early["off"], f"set_predictive changes the iterates ({early['on']} vs {early['off']})")
    (eo, ei, xo), (po, pi, xp) = res["off"], res["on"]
    check(xp < 0.4 and xp < 4 * xo + 0.02, f"predictive converges (exploitability {xp:.4f} vs {xo:.4f} off, pot 40)")
    check(abs(po + pi - 40) < 0.05 and abs(po - eo) < 0.5, f"and gives the default's EVs ({po:.3f} vs {eo:.3f})")
    check(u.cmd("set_predictive maybe").startswith("ERROR") and u.cmd("set_predictive").startswith("ERROR"),
          "set_predictive refuses an argument other than on / off")
    u.cmd("go 60 seconds")
    check(u.cmd("set_predictive off") == "ERROR: set_predictive stop the solver first", "refused while solving")
    u.cmd("stop")
    u.cmd("wait_for_solver")
    check(u.cmd("set_predictive off") == "set_predictive ok!", "accepted once stopped")
    u.cmd("free_tree")


def check_setting_errors(u):
    """A setting command that errors leaves the setting as it was (it used to assign, then reject)."""
    print("[setting errors change nothing]")
    u.cmd("set_accuracy 0.3 fraction")
    check(u.cmd("set_accuracy 5 foo").startswith("ERROR"), "set_accuracy with a bad mode errors")
    st = u.cmd("show_settings").split("\n")
    check("accuracy: 0.300000" in st and "accuracy mode: fraction" in st, "a bad set_accuracy keeps the old one")
    check(u.cmd("set_pruning on -5").startswith("ERROR"), "set_pruning with a negative period errors")
    check(u.cmd("set_pruning on") == "set_pruning ok!", "set_pruning on still takes the old period")
    u.cmd("set_accuracy 0")


def check_legacy_params(u):
    """Pio 3.10 behavior, probed black-box: show_tree_params, set_bet_sizes/set_donk_bet, unlock_all,
    atoi-style chip amounts (fractions truncate), partial set_pot, a bad set_board clears the board."""
    print("[tree params, unlock_all, chip parsing]")
    u.cmd("free_tree")
    check(u.cmd("set_board Kh9h4h2c3d") == "set_board ok!", "set_board")
    check(u.cmd("set_board 2c").startswith("ERROR"), "bad set_board errors")
    tp = u.cmd("show_tree_params").split("\n")
    check(tp[0] == "board: not set" and [l.split(":")[0] for l in tp] == ["board", "pot", "bet_sizes", "donk_bet"],
          "bad set_board clears the board; show_tree_params layout")
    u.cmd("set_board Kh9h4h2c3d")
    u.cmd("set_pot 5 6 7")
    check(u.cmd("set_pot 1 2") == "set_pot ok!", "set_pot with two values")
    check(u.cmd("set_pot 9").startswith("ERROR"), "set_pot with one value errors")
    check(u.cmd("set_eff_stack").startswith("ERROR"), "bare set_eff_stack errors")
    check(u.cmd("set_bet_sizes 33.5,75 x 50") == "set_bet_sizes ok!", "set_bet_sizes")
    check(u.cmd("set_donk_bet -1") == "set_donk_bet ok!", "set_donk_bet")
    check(u.cmd("show_tree_params") == "board: Kh 9h 4h 2c 3d \npot: 9 2 7 \nbet_sizes: 33 0 50 \ndonk_bet: TRUE",
          "show_tree_params: partial set_pot keeps the rest, sizes parse like atoi")
    check(u.cmd("set_donk_bet 0.5") == "set_donk_bet ok!" and u.cmd("show_tree_params").endswith("donk_bet: FALSE"),
          "set_donk_bet 0.5 is false")
    u.cmd("set_bet_sizes")
    check(u.cmd("unlock_all") == "ERROR: unlock_all missing/incorrect tree", "unlock_all needs a tree")
    u.cmd("set_range OOP AA,KK,QQ")
    u.cmd("set_range IP AA,KK,QQ,JJ")
    u.cmd("set_pot 0 0 61.7")
    u.cmd("set_eff_stack 200.9")
    u.cmd("clear_lines")
    for l in ("30.7", "0 30.2", "0 30.9 80.5", "40"):
        check(u.cmd("add_line " + l) == "add_line ok!", f"add_line {l} accepted")
    check(u.cmd("remove_line 40.9") == "remove_line ok!", "remove_line with a fraction")
    check(u.cmd("add_line abc").startswith("ERROR"), "add_line without a digit still errors")
    check(u.cmd("build_tree") == "build_tree ok!", "build_tree with truncated amounts")
    lines = u.cmd("show_all_lines").split("\n")
    check("r:0:b30" in lines and "r:0:c:b30:b80" in lines and "r:0:b40" not in lines,
          "fractions truncate (30.7 -> b30, 80.5 -> b80) and remove_line 40.9 removed the 40 line")
    check(u.cmd("show_node r:0").split("\n")[3].split() == ["0", "0", "61"], "set_pot 61.7 is 61")
    u.cmd("lock_node r:0:c")
    order = hand_order(u)
    aa = [i for i, h in enumerate(order) if h[0] == "A" and h[2] == "A"]
    v = ["0"] * 1326
    for i in aa:
        v[i] = "1"
    check(u.cmd("combo_lock_node r:0 " + " ".join(v)) == "combo_lock_node ok!", "combo_lock_node")
    check(u.cmd("unlock_all") == "unlock_all ok!", "unlock_all")
    check(sum(floats(u.cmd("show_locked_combos r:0:c"))) == 0, "unlock_all clears node locks")
    check(sum(floats(u.cmd("show_locked_combos r:0"))) == len(aa), "unlock_all keeps combo locks (as Pio)")
    check(u.cmd("combo_unlock_all") == "combo_unlock_all ok!", "combo_unlock_all (extension, #255)")
    check(sum(floats(u.cmd("show_locked_combos r:0"))) == 0 and "COMBO_LOCKED" not in u.cmd("show_node r:0"),
          "combo_unlock_all clears combo locks: no mask, no flag")
    u.cmd("free_tree")
    for c in ("lock_node", "combo_unlock_all", "show_node r:0", "set_rake 0.05 3", "set_icm 100 100", "clear_cache", "go 10 steps"):
        check(u.cmd(c).endswith(" missing/incorrect tree"), f"{c} without a tree: missing/incorrect tree first")

    print("[over-long lines keep their prefix]")
    u.cmd("set_board Kh9h4h")
    u.cmd("set_pot 0 0 100")
    u.cmd("set_eff_stack 200")
    u.cmd("clear_lines")
    long_msg = "ERROR: add_line Specified line is too long. Some actions were not included in the tree."
    check(u.cmd("add_line 50 50 200 200 0") == long_msg, "a line past an all-in call: Pio's add_line error")
    check(u.cmd("add_line 50 0") == "add_line ok!", "a fold ends a line exactly")
    check(u.cmd("build_tree") == "build_tree ok!", "build_tree keeps the valid prefix")
    lines = u.cmd("show_all_lines").split("\n")
    check("r:0:b50:c:?:b200:c" in lines and not any(l.startswith("r:0:b50:c:?:b200:c:") for l in lines),
          "the over-long line stops at the all-in call")
    # add_line checks the line against the current config (probed on Pio 3.10): an amount below
    # the bet faced is "Incorrect bet size." (0 facing a bet is a fold), and with no stack set
    # Pio has no all-in root, so nothing is "too long" before the river.
    bad_size = "ERROR: add_line Incorrect bet size."
    u.cmd("clear_lines")
    check(u.cmd("add_line 50 30") == bad_size, "an amount between own investment and the bet faced")
    check(u.cmd("add_line 50 50 100 0") == bad_size, "an amount below own investment")
    u.cmd("clear_lines")
    u.cmd("set_eff_stack 0")
    check(u.cmd("add_line 75 200") == "add_line ok!", "no stack set: no all-in root at add time (Pio)")
    check(u.cmd("add_line 50 50 200 200 0") == bad_size, "no stack set: amounts are still checked")
    check(u.cmd("add_line 0 0 0 0 0 0 0") == long_msg, "no stack set: past the river is too long")
    u.cmd("clear_lines")
    u.cmd("set_eff_stack 200")

    print("[rake and ICM belong to the tree]")
    u.cmd("set_board KhQs7d4c2s")
    u.cmd("set_pot 0 0 100")
    u.cmd("set_eff_stack 200")
    u.cmd("clear_lines")
    u.cmd("add_line 75 200")
    u.cmd("build_tree")
    path = "r:0:b75:b200:c"
    check(u.cmd(f"show_win_evs OOP {path}") == "300 -200 50", "no rake")
    u.cmd("set_rake 0.05 3")
    check(u.cmd(f"show_win_evs OOP {path}") == "297 -200 48.5", "set_rake on the tree")
    u.cmd("build_tree")
    check(u.cmd(f"show_win_evs OOP {path}") == "300 -200 50", "build_tree starts without rake (Pio)")
    for c in ("set_icm_point OOP 0 0", "set_icm_point OOP 200 40", "set_icm_point OOP 400 66",
              "set_icm_point IP 0 0", "set_icm_point IP 300 52", "set_icm_point IP 500 72", "set_icm 200 300"):
        u.cmd(c)
    check(u.cmd(f"show_win_evs OOP {path}") == "39 -40 6.5", "set_icm on the tree")
    u.cmd("build_tree")
    check(u.cmd(f"show_win_evs OOP {path}") == "300 -200 50", "build_tree starts without ICM (Pio)")
    check(u.cmd("set_icm 200 300") == "set_icm ok!" and u.cmd(f"show_win_evs OOP {path}") == "39 -40 6.5",
          "the ICM points survive build_tree")
    u.cmd("reset_icm_tables")
    u.cmd("free_tree")


def check_framing(exe):
    """Raw stdout around the terminator and exit, byte for byte as PioSOLVER 3.10.1 printed it for
    the same input (black-box, 2026-11-04): reset_end_string answers without a terminator line and
    leaves the later answers bare; nothing follows exit. quit is our alias (Pio rejects it)."""
    print("[framing: reset_end_string, exit, quit]")

    def raw(lines):
        p = subprocess.run([exe], input="".join(l + "\n" for l in lines), capture_output=True,
                           text=True, timeout=60)
        out = p.stdout
        return out[out.index("set_end_string ok!"):], p.returncode

    out, rc = raw(["set_end_string END", "is_ready", "reset_end_string", "is_ready",
                   "set_end_string XX", "is_ready", "exit", "is_ready"])
    want = ("set_end_string ok!\nEND\nis_ready ok!\nEND\nreset_end_string ok!\nis_ready ok!\n"
            "set_end_string ok!\nXX\nis_ready ok!\nXX\n")
    check(out == want and rc == 0, f"reset_end_string / exit framing matches Pio ({out!r}, rc {rc})")
    out, rc = raw(["set_end_string END", "quit", "is_ready"])
    check(out == "set_end_string ok!\nEND\n" and rc == 0, f"quit exits like exit ({out!r}, rc {rc})")


def check_exit_while_parked(exe):
    """The input ending while a solve is parked by hold must end the process (#293). run() set the stop
    flag without waking the parked solver thread, then joined it forever: a viewer that died mid-burst
    left its solver, and the whole tree's memory, behind. exit itself was fine (stop_solver releases)."""
    print("[input ends while a solve is parked]")
    setup = ["set_range OOP AA,KK,QQ,AK", "set_range IP AA,KK,JJ,AQ", "set_board KhQs7d4c2s", "set_pot 0 0 100",
             "set_eff_stack 100", "add_line 50 100", "add_line 0 50 100", "build_tree", "set_accuracy 0", "go", "hold"]
    for tail, what in ((["exit"], "exit"), ([], "end of input")):
        try:
            p = subprocess.run([exe], input="".join(l + "\n" for l in setup + tail), capture_output=True,
                               text=True, timeout=30)
            check(p.returncode == 0 and "hold ok!" in p.stdout, f"{what} after hold during a solve ends the process")
        except subprocess.TimeoutExpired:
            check(False, f"{what} after hold during a solve ends the process (hung for 30 s)")


def check_save_robustness(exe):
    """#360: corrupt or crafted saves give an ERROR, never a crash or a huge allocation, and a tree loaded
    from a truncated save is dumped no deeper than it has solved data."""
    import gzip
    import struct
    print("[save robustness]")
    setup = ["set_threads 2", "set_board Kh9h4h2c",
             "set_range OOP 22+,A2s+,K7s+,Q9s+,J9s+,T9s,ATo+,KJo+",
             "set_range IP 22+,A4s+,K8s+,Q9s+,J9s+,T9s,98s,A9o+,KTo+,QJo",
             "set_pot 0 0 100", "set_eff_stack 400", "clear_lines", "add_line 0 0 33 33", "add_line 0 33 33 100 100",
             "build_tree"]

    def run(lines):
        p = subprocess.run([exe], input="\n".join(lines + ["exit"]) + "\n", capture_output=True, text=True, timeout=300)
        return p.returncode, p.stdout

    with tempfile.TemporaryDirectory() as td:
        full, nr, b = (os.path.join(td, n) for n in ("full.cfr", "nr.cfr", "b.cfr"))
        rc, out = run(setup + ["go 200 steps", "wait_for_solver", f'dump_tree "{full}"', f'dump_tree "{nr}" no_rivers',
                               f'load_tree "{nr}"', f'dump_tree "{b}"', f'load_tree "{b}"', "calc_results"])
        ex = [float(l.split(":")[1]) for l in out.splitlines() if l.startswith("Exploitable for:")]
        check(rc == 0 and ex and ex[-1] < 1.0,
              f"a full dump of a no_rivers load keeps it truncated: re-solved, not unsolved rivers (exploitable {ex[-1:]})")
        raw = bytearray(gzip.open(full).read())
        cfglen = struct.unpack_from("<I", raw, 18)[0]
        mlen_off = 22 + cfglen
        flags_off = mlen_off + 8 + 16

        def crafted(name, fn):
            d = bytearray(raw)
            fn(d)
            path = os.path.join(td, name + ".cfr")
            with gzip.open(path, "wb") as f:
                f.write(bytes(d))
            rc, out = run([f'load_tree "{path}"', "show_locked_combos r:0", "go 2 steps", "wait_for_solver"])
            first = next((l for l in out.splitlines() if "load_tree" in l), "")
            check(rc == 0 and first.startswith("ERROR") and "file format error" in first,
                  f"crafted save ({name}): {first[:70]} (rc {rc})")
        crafted("truncate field 7", lambda d: struct.pack_into("<I", d, 12, 7))
        crafted("metadata size 2^34", lambda d: struct.pack_into("<Q", d, mlen_off, 1 << 34))
        crafted("combo-lock flag without a mask", lambda d: d.__setitem__(flags_off, d[flags_off] | 2))
        # a lazily loaded save that disappears: its segments can't be read -> ERROR, not std::terminate
        gone = os.path.join(td, "gone.cfr")
        with open(full, "rb") as src, open(gone, "wb") as dst:
            dst.write(src.read())
        p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        p.stdin.write(f'load_tree "{gone}"\nis_ready\n')
        p.stdin.flush()
        time.sleep(1.0)
        os.remove(gone)
        o, _ = p.communicate("load_all_nodes\ncalc_results\nexit\n", timeout=120)
        check(p.returncode == 0 and "ERROR" in o and "terminate" not in o,
              f"a lazy load whose file is gone answers ERROR (rc {p.returncode})")
        # #376: go on such a tree answers once (the ERROR), not "go ok!" and then an ERROR
        with open(full, "rb") as src, open(gone, "wb") as dst:
            dst.write(src.read())
        p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        p.stdin.write(f'set_end_string END\nload_tree "{gone}"\nis_ready\n')
        p.stdin.flush()
        time.sleep(1.0)
        os.remove(gone)
        o, _ = p.communicate("go 2 steps\ngo_partial r:0 2 steps\nis_ready\nexit\n", timeout=120)
        tail = o[o.index("is_ready ok!") + len("is_ready ok!"):] if "is_ready ok!" in o else o
        blocks = [b.strip() for b in tail.split("END") if b.strip()]
        check(p.returncode == 0 and "go ok!" not in tail and "go_partial ok!" not in tail
              and len(blocks) == 3 and blocks[0].startswith("ERROR: go ") and blocks[1].startswith("ERROR: go_partial")
              and blocks[2] == "is_ready ok!",
              f"go / go_partial on an unreadable lazy tree answer once each ({blocks[:3]})")


def check_geometric_turns(exe):
    """Strong Smart trees (#650): geometric_turns keeps one turn bet (the configured size closest to the
    geometric bet over turn and river) and one raise; browsing and saves map the trained turn onto the
    configured one, the sizes it left out at 0."""
    def run(u, command):
        reply = u.cmd(command)
        assert not reply.startswith("ERROR"), (command, reply)
        return reply

    def setup(u):
        for cmd in ("set_threads 4", "set_accuracy 0", "set_board Ah3cQd", "set_pot 0 0 100", "set_eff_stack 1000",
                    "set_range OOP KK,JJ,87s,AQs,98s,TT,44,22,AKo", "set_range IP 99,77,TT,AQs,KJs,55,66,ATo"):
            run(u, cmd)
        # flop: check or bet 50; turn after check-check: OOP bets 20 / 50 / 100, IP raises a 100 to 300 or
        # 600; river: bet 50 or all-in
        for line in ("0 50", "0 0 20", "0 0 50", "0 0 100", "0 0 100 300", "0 0 100 600",
                     "0 0 0 0 50", "0 0 0 0 1000", "0 0 100 100 150", "0 0 20 20 70"):
            run(u, "add_line " + line)

    def children(u, node):
        return [b.split("\n")[0].strip() for b in re.split(r"child \d+:\n", run(u, "show_children " + node))[1:]]

    u = Upi(exe)
    try:
        setup(u)
        medium = int(re.search(r"v4_small\): (\d+)", run(u, "estimate_schematic_tree smart_rivers")).group(1))
        strong = int(re.search(r"v4_small\): (\d+)", run(u, "estimate_schematic_tree smart_rivers geometric_turns")).group(1))
        run(u, "build_tree smart_rivers geometric_turns")
        turn = "r:0:c:c:2s"
        kept = sorted(children(u, turn))
        check(kept == [turn + ":b100", turn + ":c"],
              f"geometric_turns keeps the check and the bet closest to the geometric one, 100 of 20/50/100 ({kept})")
        raises = sorted(c.rsplit(":", 1)[1] for c in children(u, turn + ":b100"))
        check(raises == ["b300", "c", "f"],
              f"and facing it the raise closest to leaving a pot-sized river bet, 300 of 300/600 ({raises})")
        run(u, "go 40 steps")
        run(u, "wait_for_solver")
        played = floats(run(u, f"show_range OOP {turn}:b100:c:5h"))
        left_out = floats(run(u, f"show_range OOP {turn}:b20:c:5h"))
        check(sum(played) > 0 and sum(left_out) == 0,
              "browsing a river: the trained turn bet reaches it, a size the turn left out does not")
        strategy = floats(run(u, f"show_strategy {turn}:b100:c:5h"))
        check(len(strategy) > 0 and all(v == v for v in strategy), "a river below the trained turn bet has a strategy")
        with tempfile.TemporaryDirectory() as tmp:
            save = os.path.join(tmp, "strong.cfr")
            run(u, f'dump_tree "{save}" no_rivers')
            v = Upi(exe)
            try:
                run(v, "set_threads 4")
                run(v, f'load_tree "{save}" full')
                configured = children(v, turn)
                s = floats(run(v, f"show_strategy {turn}"))
                A = len(configured)
                live = [h for h in range(1326) if sum(s[a * 1326 + h] for a in range(A)) > 0]
                at = {c.rsplit(":", 1)[1]: a for a, c in enumerate(configured)}
                check(A == 4 and live and all(abs(sum(s[a * 1326 + h] for a in range(A)) - 1) < 1e-3 for h in live)
                      and all(s[at[b] * 1326 + h] == 0 for b in ("b20", "b50") for h in live),
                      f"a saved Strong tree reopens with the configured turn, the sizes it left out at 0 ({configured})")
            finally:
                v.close()
        check(strong < medium, f"Strong is smaller than Medium ({strong} against {medium} MB)")
    finally:
        u.close()


def check_prune_rare(exe):
    """prune_rare (#652): a short solve finds the turn lines the Smart tree plays rarely, and the tree the flop
    is solved on keeps one bet and the all-in there; the same build twice is the same tree, browsing and
    saves work as on Medium."""
    def run(u, command):
        reply = u.cmd(command)
        assert not reply.startswith("ERROR"), (command, reply)
        return reply

    setup = ("set_threads 4", "set_accuracy 0", "set_board Ah3cQd", "set_pot 0 0 100", "set_eff_stack 1000",
             "set_range OOP KK,JJ,87s,AQs,98s,TT,44,22,AKo", "set_range IP 99,77,TT,AQs,KJs,55,66,ATo")
    # turn after flop check-check: OOP bets 20 / 50 / 100 (and IP raises a 100 to 300 or 600); a flop
    # check-raise re-raised (rare) with three turn bets below it
    lines = ("0 50", "0 0 20", "0 0 50", "0 0 100", "0 0 100 300", "0 0 100 600", "0 0 0 0 50", "0 0 0 0 1000",
             "0 50 150 400 400 500", "0 50 150 400 400 700", "0 50 150 400 400 1000")

    def built(build):
        u = Upi(exe)
        for cmd in setup:
            run(u, cmd)
        for line in lines:
            run(u, "add_line " + line)
        run(u, build)
        return u

    medium = built("build_tree smart_rivers")
    full_count = int(re.search(r"TOTAL: (\d+)", medium.cmd("node_count")).group(1))
    unpruned = built("build_tree smart_rivers prune_rare")
    check(unpruned.cmd("node_count") == medium.cmd("node_count"), "prune_rare leaves a tree under a million nodes as it is")
    fresh_strategy = run(medium, "show_strategy r:0:c")
    # Below the threshold the initial build is kept (#726). It must start and solve like a plain Smart tree.
    for u in (medium, unpruned):
        run(u, "go 5 steps")
        run(u, "wait_for_solver")
    check(run(unpruned, "show_strategy r:0:c") == run(medium, "show_strategy r:0:c"),
          "below the threshold the Smart tree solves identically with prune_rare")
    medium.close()
    unpruned.close()
    pruned = built("build_tree smart_rivers prune_rare_any_size")  # a tree this small skips it otherwise
    again = built("build_tree smart_rivers prune_rare_any_size")
    try:
        count = lambda u: u.cmd("node_count")
        check(count(pruned) == count(again), "prune_rare builds the same tree twice")
        n = int(re.search(r"TOTAL: (\d+)", count(pruned)).group(1))
        check(n < full_count, f"prune_rare_any_size prunes the rare turn lines ({n} against {full_count} nodes)")
        check(run(pruned, "show_iters") == "0" and
              run(pruned, "show_strategy r:0:c") == fresh_strategy,
              "the rough solve leaves neither iterations nor strategy on the final tree")
        run(pruned, "go 30 steps")
        run(pruned, "wait_for_solver")
        river = "r:0:c:c:2s:c:c:5h"
        check(sum(floats(run(pruned, "show_range OOP " + river))) > 0, "a river below the common turn line has its ranges")
        rare = "r:0:c:b50:b150:b400:c:2s"
        kept = [b.split("\n")[0] for b in re.split(r"child \d+:\n", run(pruned, "show_children " + rare))[1:]]
        check(sum(k.rsplit(":", 1)[1].startswith("b") for k in kept) == 1, f"the re-raised flop's turn keeps one bet ({kept})")
        with tempfile.TemporaryDirectory() as tmp:
            save = os.path.join(tmp, "pruned.cfr")
            run(pruned, f'dump_tree "{save}" no_rivers')
            v = Upi(exe)
            try:
                run(v, f'load_tree "{save}" full')
                configured = [b.split("\n")[0] for b in re.split(r"child \d+:\n", run(v, "show_children r:0:c:c:2s"))[1:]]
                check(len(configured) == 4, f"a pruned save reopens with every configured turn size ({configured})")
            finally:
                v.close()
    finally:
        pruned.close()
        again.close()

    # The rough solve on the GPU the solve would take (#654): the whole tree's under v4_gpu, both devices' under
    # v4_hybrid, the CPU's under a CPU algorithm; the same rare lines, so the same tree. WSOLVER_HYBRID_DEBUG
    # says where it ran (stderr).
    probe = Upi(exe)
    try:
        listing = probe.cmd("list_algorithms")
    finally:
        probe.close()
    if "v4_gpu," not in listing:
        print("  (rough solve on the GPU: skipped, no GPU)")
        return

    def rough(algorithm, storage="auto"):
        env = dict(os.environ, WSOLVER_HYBRID_DEBUG="1")
        env.pop("WSOLVER_HYBRID", None)
        script = ["set_algorithm " + algorithm, "small_strats " + storage, *setup, *("add_line " + line for line in lines),
                  "build_tree smart_rivers prune_rare_any_size", "node_count", "exit"]
        p = subprocess.run([exe], input="\n".join(script) + "\n", capture_output=True, text=True, env=env, timeout=600)
        nodes = re.search(r"TOTAL: (\d+)", p.stdout)
        return (nodes.group(1) if nodes else None), [line for line in p.stderr.splitlines() if "rough solve" in line]

    on_cpu, on_gpu = rough("auto"), rough("v4_gpu")
    check(on_cpu[1] == [] and len(on_gpu[1]) == 1 and "15 of 15 iterations on the GPU," in on_gpu[1][0] and
          on_gpu[0] == on_cpu[0] and on_cpu[0] is not None,
          f"the rough solve runs on the GPU the solve takes, and prunes what the CPU's does ({on_gpu[1]}, "
          f"{on_gpu[0]} nodes against {on_cpu[0]})")
    if "v4_hybrid," in listing:
        on_both = rough("v4_hybrid")
        check(len(on_both[1]) == 1 and "15 of 15 iterations on the CPU and GPU (GPU " in on_both[1][0] and
              on_both[0] == on_cpu[0],
              f"under v4_hybrid on both devices, the same tree ({on_both[1]}, {on_both[0]} nodes)")
        # A 16-bit tree too, under v4_gpu as well (the GPU alone takes no 16-bit rows, #715). Both devices leave the
        # river's sums alone, as the CPU does (the GPU's river kernels skip them, and its words of them stay untouched,
        # so a 16 GB M4 takes HUNL SRP Medium's at 75%): the rare lines the CPU's 16-bit rough solve finds.
        cpu16, both16, gpu16 = rough("auto", "on"), rough("v4_hybrid", "on"), rough("v4_gpu", "on")
        check(cpu16[1] == [] and cpu16[0] is not None and
              all(len(r[1]) == 1 and "15 of 15 iterations on the CPU and GPU (GPU " in r[1][0] and r[0] == cpu16[0]
                  for r in (both16, gpu16)),
              f"a 16-bit tree's rough solve on both, under v4_hybrid and v4_gpu, prunes what the CPU's does "
              f"({both16[1]}, {gpu16[1]}; {both16[0]}, {gpu16[0]} nodes against {cpu16[0]})")


def check_flop_update_order(exe, test_metal=True):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "viewer"))
    from server import tree_build_command

    medium = "build_tree smart_rivers"
    automatic = medium + " auto_flop_order"
    opening = tree_build_command("build_tree", True)
    metal_available = False
    if test_metal:
        probe = Upi(exe)
        try:
            metal_available = "v4_gpu," in probe.cmd("list_algorithms")
        finally:
            probe.close()

    def solve(build=automatic, *, board="Ah3cQd", lines=("0 30 90",), first=None, storage="off",
              override=None, load=None, save=None, go="go 4 steps", algorithm="auto", predictive=False, edit=False, recalc=False, ranges=("KK,JJ,87s", "QQ,TT,AQs")):
        u = Upi(exe)
        try:
            def run(command):
                reply = u.cmd(command)
                assert not reply.startswith("ERROR"), (command, reply)
                return reply
            for cmd in ("set_algorithm " + algorithm, "set_threads 1", "small_strats " + storage,
                        "set_avg_delay 0", "set_accuracy 0", "set_collapse_checkdowns on"):
                run(cmd)
            if first:
                run("set_first_iteration_player " + first)
            if load:
                if predictive:
                    run("set_predictive on")
                run("load_tree " + load + " full")
            else:
                for cmd in ("set_board " + board, "set_pot 0 0 100", "set_eff_stack 300",
                            "set_range OOP " + ranges[0], "set_range IP " + ranges[1]):
                    run(cmd)
                for line in (*lines, "0 0 0 0 10", "0 0 0 0 30", "0 0 0 0 65"):
                    run("add_line " + line)
                run(build)
                if predictive:
                    run("set_predictive on")
            if edit:
                run("set_strategy r:0:c " + ".8 " * 1326 + ".2 " * 1326)
            run("set_info_freq 8")
            if recalc:
                run("set_recalc_accuracy 1 1 1")
                run("show_strategy r:0:c:c:2s:c:c:5h")
            if override:
                run("set_first_iteration_player " + override)
            for command in go.splitlines():
                run(command)
                run("wait_for_solver")
            if algorithm == "v4_gpu":
                assert ["SOLVER: device gpu"] in u.solver_msgs
            if save:
                run("dump_tree " + save + " lossless")
            return floats(run("show_strategy r:0:c"))
        finally:
            u.close()

    opening_ranges = ("KK,JJ,87s,AQs,98s,TT,44,22,AKo", "99,77,TT,AQs,KJs,55,66,ATo")

    def check_opening(algorithm):
        opts = {"algorithm": algorithm, "ranges": opening_ranges}
        nine = solve(opening, go="go 9 steps", **opts)
        check(nine != solve(automatic, go="go 9 steps", **opts) and
              nine == solve(opening, go="go 8 steps\ngo 1 steps", **opts),
              "opening regret matching switches consistently after eight steps on " + algorithm)
        check(solve(opening, edit=True, **opts) == solve(automatic, edit=True, **opts),
              "opening regret matching respects explicit mixed strategies on " + algorithm)
        return nine

    opening_cpu = check_opening("auto")
    ip = solve(medium, first="IP")
    oop = solve(medium, first="OOP")
    check(ip != oop and solve(medium) == oop and solve() == ip,
          "the app's forced-check rainbow flop starts IP, ordinary UPI starts OOP")
    check(solve(first="OOP") == oop and solve(override="OOP") == oop,
          "an explicit OOP order wins before and after the automatic build")
    for setup in (dict(board="Ah3hQd"), dict(board="AhAcQd"), dict(lines=("0 30 90", "25"))):
        check(solve(**setup) == solve(first="IP", **setup) != solve(first="OOP", **setup),
              "a flop of any suits, paired, or where OOP may bet starts IP too (#591): " + str(setup))
    for setup in (dict(lines=("0 300",)), dict(predictive=True), dict(build="build_tree auto_flop_order"),
                  dict(build="build_tree single_river_size auto_flop_order")):
        check(solve(**setup) == solve(first="OOP", **setup), "retains the standard order for " + str(setup))
    check(solve(storage="on") == solve(first="IP", storage="on") != solve(first="OOP", storage="on"),
          "16-bit rows start IP too (#578)")
    check(solve(opening, storage="on") != solve(automatic, storage="on"),
          "16-bit rows take the square-root opening too (#578)")
    check(solve(opening, predictive=True) == solve(automatic, predictive=True) and
          solve(opening, first="IP") == ip,
          "predictive CFR and explicit player selection use conventional regret weights")
    extra = ("0 30 90", "0 50 110")
    check(solve(lines=extra) == solve(first="IP", lines=extra), "two opening IP bet sizes also start IP")
    partial = "go_partial r:0:c 4 steps"
    check(solve(opening, go=partial) == solve(go=partial) == solve(medium, go=partial), "a subtree solve keeps its own update order")
    with tempfile.TemporaryDirectory() as tmp:
        marked, unmarked = (os.path.join(tmp, n + ".cfr") for n in ("auto", "standard"))
        opening_save = os.path.join(tmp, "opening.cfr")
        solve(opening, save=opening_save, ranges=opening_ranges)
        continued = solve(load=opening_save, go="go 5 steps")
        check(continued == solve(load=opening_save, go="go 4 steps\ngo 1 steps") and
              continued != solve(load=opening_save, go="go 5 steps", first="IP"),
              "lossless resume retains the opening until the eighth iteration across go commands")
        def check_recalc(algorithm):
            opts = {"load": opening_save, "go": "go 5 steps", "algorithm": algorithm, "recalc": True}
            check(solve(**opts) == solve(override="IP", **opts),
                  "training a missing river ends the opening on " + algorithm)
        check_recalc("auto")
        if metal_available:
            check_recalc("v4_gpu")
        solve(save=marked)
        solve(medium, save=unmarked)
        resumed = solve(load=marked)
        check(resumed == solve(load=marked, first="IP") and resumed != solve(load=marked, first="OOP"),
              "a lossless fresh-session resume honors the automatic order and an explicit override")
        predictive = dict(predictive=True)
        default = solve(load=marked, **predictive)
        check(default == solve(load=marked, first="OOP", **predictive) and default != solve(load=marked, first="IP", **predictive),
              "a marked save respects the current solve mode and explicit order for " + str(predictive))
        sixteen = dict(storage="on")
        default = solve(load=marked, **sixteen)
        check(default == solve(load=marked, first="IP", **sixteen) and default != solve(load=marked, first="OOP", **sixteen),
              "a marked save resumes IP first on 16-bit rows too, and an explicit order wins (#578)")
        check(solve(load=unmarked) == solve(load=unmarked, first="OOP"),
              "a save without an ordering flag retains the UPI default")
    if metal_available:
        opening_gpu = check_opening("v4_gpu")
        check(max(abs(a - b) for a, b in zip(opening_cpu, opening_gpu)) < .002,
              "CPU and GPU agree after switching to ordinary regret weights")
        gpu = solve(algorithm="v4_gpu")
        check(gpu == solve(medium, first="IP", algorithm="v4_gpu") and
              gpu != solve(medium, first="OOP", algorithm="v4_gpu"),
              "the GPU applies the automatic flop order on every iteration")
        cpu = solve(go="go 2 steps")
        gpu = solve(go="go 2 steps", algorithm="v4_gpu")
        check(max(abs(a - b) for a, b in zip(cpu, gpu)) < 0.002,
              "GPU and CPU agree when the opening order first changes the average strategy")


def check_sampled_averaging(exe):
    import gzip
    import struct
    from pathlib import Path

    u = Upi(exe)
    try:
        def run(cmd):
            reply = u.cmd(cmd)
            assert not reply.startswith("ERROR"), (cmd, reply)
            return reply

        def steps(n):
            run(f"go {n} steps")
            run("wait_for_solver")
            return run("show_strategy r:0:c")

        with tempfile.TemporaryDirectory() as tmp:
            old, sampled, awaiting, mid = (Path(tmp, name) for name in ("legacy", "sampled", "awaiting", "middle"))
            for cmd in ("set_threads 1", "set_union_hands on", "set_collapse_checkdowns on",
                        "set_board Ah3cQd", "set_pot 0 0 100", "set_eff_stack 300",
                        "set_range OOP KK,JJ,87s,AQs,98s,TT,44,22,AKo", "set_range IP 99,77,TT,AQs,KJs,55,66,ATo",
                        "add_line 0 30 90", "add_line 0 0 0 0 10", "add_line 0 0 0 0 30", "add_line 0 0 0 0 65", "build_tree",
                        f'dump_tree "{old}" lossless', "set_info_freq 8", "set_accuracy 0"):
                run(cmd)
            # Put the lossless config flags of a large eligible tree on this small fixture.
            raw = bytearray(gzip.decompress(old.read_bytes()))
            flags = 22 + struct.unpack_from("<I", raw, 18)[0] - 1
            assert raw[flags] == 1  # union hands
            raw[flags] |= 2 | 4  # automatic IP first and square-root opening
            packed, eligible = Path(tmp, "packed"), Path(tmp, "packed-ready")
            for path, mode in ((old, 0), (sampled, 16), (awaiting, 32), (packed, 16 | 64), (eligible, 32 | 64)):
                raw[flags] = 7 | mode
                path.write_bytes(gzip.compress(raw))

            paired = Path(tmp, "packed-sums")
            raw[flags] = 7 | 16 | 64 | 128
            paired.write_bytes(gzip.compress(raw))

            def root_record(data):
                metadata = 22 + struct.unpack_from("<I", data, 18)[0]
                return metadata + 8 + struct.unpack_from("<Q", data, metadata)[0]

            order = run("show_hand_order").split()
            oop = floats(run("show_range OOP r:0"))
            ip = floats(run("show_range IP r:0"))
            hands = sum(o > 0 or i > 0 for o, i in zip(oop, ip))
            history = struct.pack(f"<{2 * hands}f", *[(-4., 16.)[h % 2] for h in range(hands)],
                                  *[float(h % 7) for h in range(hands)])
            root = root_record(raw)
            assert raw[root:root + len(history)] == bytes(len(history))
            raw[root:root + len(history)] = history
            historical = Path(tmp, "historical-forced-check")
            historical.write_bytes(gzip.compress(raw))

            def saved_mode(path):
                data = gzip.decompress(path.read_bytes())
                return data[21 + struct.unpack_from("<I", data, 18)[0]] & (16 | 32 | 64 | 128)

            run(f'load_tree "{sampled}" full')
            run(f'dump_tree "{mid}"')
            check(saved_mode(mid) == 0, "frequency-only saves omit the averaging schedule")

            devices = ["v4_large"]
            if "v4_gpu," in run("list_algorithms"):
                devices.append("v4_gpu")
            results = []
            for device in devices:
                run("set_algorithm " + device)
                run(f'load_tree "{old}" full')
                dense = steps(33)
                check(steps(1) != dense, "historical lossless saves update the strategy on step 34 on " + device)
                run(f'load_tree "{awaiting}" full')
                run(f'dump_tree "{mid}" lossless')
                run(f'load_tree "{mid}" full')
                run("set_accuracy 0.003 fraction")
                run("go")
                run("wait_for_solver")
                run(f'dump_tree "{mid}" lossless')
                check(saved_mode(mid) == 16,
                      "an eligible pre-go lossless save elects sampling at 0.3% on " + device)
                run(f'load_tree "{awaiting}" full')
                run("set_accuracy 1e-10")
                steps(33)
                check(steps(1) != dense, "fixed-step first go elects dense averaging on " + device)
                run("set_accuracy 0")
                run(f'load_tree "{sampled}" full')
                eight = steps(8)
                check(steps(1) == eight, "early sampling holds the published strategy at step 9 on " + device)
                reset = steps(24)
                check(reset == dense and steps(2) == reset, "step 33 resets the average before sampling on " + device)
                run(f'dump_tree "{mid}" lossless')
                published = steps(2)
                stats = run("calc_results")
                check(published != reset, "step 37 publishes a new sampled average on " + device)
                run(f'load_tree "{mid}" full')
                check(steps(2) == published and run("calc_results") == stats,
                      "off-grid lossless continuation reproduces the published policy and best response on " + device)
                last = steps(60)
                check(steps(1) != last, "dense strategy updates resume at step 98 on " + device)
                if device == "v4_gpu":
                    assert ["SOLVER: device gpu"] in u.solver_msgs
                results.append(floats(published))
            packed_results, paired_results = [], []
            for device in devices:
                run("set_algorithm " + device)
                run(f'load_tree "{eligible}" full')
                run("set_accuracy 0.3")
                run("go")
                run("wait_for_solver")
                run(f'dump_tree "{mid}" lossless')
                expected_mode = 16 | 64 if device == "v4_gpu" else 16
                check(saved_mode(mid) == expected_mode, "only a new GPU target solve elects compact regrets on " + device)

                run("set_accuracy 0")
                run(f'load_tree "{sampled}" full')
                full8 = steps(8)
                full37 = steps(29)
                run(f'load_tree "{packed}" full')
                run("set_info_freq 1000")
                uninterrupted = steps(37)
                run(f'load_tree "{packed}" full')
                run("set_info_freq 1")
                check(steps(8) == full8, "the compact trajectory has eight full-precision opening sweeps on " + device)
                steps(1)
                run(f'dump_tree "{mid}" lossless')
                check(saved_mode(mid) == (16 | 64), "a compact solve saves its precision at iteration nine on " + device)
                run(f'load_tree "{mid}" full')
                continued = steps(28)
                reported = run("calc_results")
                run("clear_cache")
                check(continued == uninterrupted and continued != full37 and run("calc_results") == reported,
                      "compact reports and a lossless restart reproduce the uninterrupted solve on " + device)
                packed_results.append(floats(continued))
                run(f'load_tree "{paired}" full')
                run("set_info_freq 1000")
                early_average = steps(12)
                early_result = run("calc_results")
                run(f'load_tree "{paired}" full')
                run("set_info_freq 1")
                steps(6)
                run(f'dump_tree "{mid}" lossless')
                run(f'load_tree "{mid}" full')
                check(steps(6) == early_average and run("calc_results") == early_result,
                      "an opening FP16 average survives a lossless restart and the regret precision change on " + device)
                run(f'load_tree "{paired}" full')
                published = steps(33)
                check(steps(2) == published, "skipped sweeps retain the packed average on " + device)
                run(f'dump_tree "{mid}" lossless')
                check(saved_mode(mid) == (16 | 64 | 128), "lossless preserves both precision flags on " + device)
                next_average = steps(2)
                run("clear_cache")
                actual = run("calc_results")
                run(f'load_tree "{paired}" full')
                u.solver_msgs.clear()
                steps(38)
                reports = [b[1:] for b in u.solver_msgs if b and b[0].startswith("running time")]
                check(len(reports) == 38 and "\n".join(reports[36]) == actual,
                      "the packed step-37 report matches the committed best response on " + device)
                run(f'load_tree "{mid}" full')
                check(steps(2) == next_average and run("calc_results") == actual and next_average != continued,
                      "the packed average resumes exactly at its next retained sweep on " + device)
                paired_results.append(floats(next_average))
                at97 = steps(60)
                check(steps(1) == at97, "iteration 98 retains the packed iteration-97 average on " + device)
                run(f'dump_tree "{mid}" lossless')
                at99 = steps(1)
                run(f'load_tree "{mid}" full')
                check(at99 != at97 and steps(1) == at99,
                      "a lossless split across the two-sweep update reproduces the iteration-99 strategy on " + device)
                run(f'load_tree "{historical}" full')
                u.solver_msgs.clear()
                steps(13)
                run(f'dump_tree "{mid}" lossless')
                run(f'load_tree "{mid}" full')
                check(steps(24) == next_average and run("calc_results") == actual,
                      "historical forced rows leave the downstream strategy and best response unchanged on " + device)
                run(f'dump_tree "{mid}" lossless')
                saved = gzip.decompress(mid.read_bytes())
                offset = root_record(saved)
                # #567: a decision with one action stores nothing (its strategy is 1 whatever its rows hold), so
                # the historical rows are read past and a save writes the zeros of the shared row there.
                check(saved[offset:offset + len(history)] == bytes(len(history)),
                      "the forced check's historical rows are read past and saved as zeros on " + device)
                if device == "v4_gpu":
                    assert ["SOLVER: device gpu"] in u.solver_msgs
                expected = [float(weight > 0 and "2s" not in (hand[:2], hand[2:])) for weight, hand in zip(oop, order)]
                check(floats(run("show_strategy r:0:c:c:2s")) == expected,
                      "the forced turn check plays every in-range unblocked combo with probability one on " + device)
                run("lock_node r:0")
                before = [float(line.split(": ")[1]) for line in run("calc_results").splitlines()]
                run("set_incentives_node r:0 7")
                adjusted = [float(line.split(": ")[1]) for line in run("calc_results").splitlines()]
                check(all(abs(value - prev - delta) < .002 for value, prev, delta in
                          zip(adjusted, before, (7, 0, 7, 0, 0))),
                      "a locked forced check still earns its incentive in both EV and best response on " + device)
                for go in ("go", "go 1 steps", "go 0 seconds"):
                    run(f'load_tree "{paired}" full')
                    run("set_accuracy 0.1")
                    run(go)
                    run("wait_for_solver")
                    run(f'dump_tree "{mid}" lossless')
                    check(saved_mode(mid) == 16, f"{go} honors a tighter target with full-precision regrets on {device}")
            if len(packed_results) == 2:
                check(max(abs(a - b) for a, b in zip(*packed_results)) < .02,
                      "the CPU continuation policy and the GPU agree with compact regrets")

                check(max(abs(a - b) for a, b in zip(*paired_results)) < .02,
                      "CPU and GPU agree on the resumed FP16 flop strategy")
                run("set_algorithm v4_gpu")
                run("set_accuracy 0")
                run(f'load_tree "{paired}" full')
                u.solver_msgs.clear()
                run("set_info_freq 8")
                run("go 124 steps")
                deadline = time.monotonic() + 15
                while int(run("show_iters")) < 98:
                    if time.monotonic() >= deadline:
                        raise AssertionError("compact GPU solve did not reach the hold")
                    time.sleep(.001)
                run("hold")
                held = int(run("show_iters"))
                assert 98 <= held < 124
                run(f'dump_tree "{mid}" lossless')
                original = run("calc_results")
                run("lock_node r:0:c:b30")
                run("release")
                run("wait_for_solver")
                fallback = run("show_strategy r:0:c"), run("calc_results")
                check(any(m[0].startswith("SOLVER: device cpu") for m in u.solver_msgs),
                      "editing a held compact GPU solve uses CPU for the remaining sweeps")
                run("set_algorithm v4_large")
                run(f'load_tree "{mid}" full')
                check(run("calc_results") == original, "the held lossless checkpoint contains the committed regrets")
                run("lock_node r:0:c:b30")
                resumed = steps(124 - held), run("calc_results")
                check(resumed == fallback, "a CPU reload and the live GPU fallback finish identically")

            run("set_algorithm v4_large")
            for initial, accuracy in ((old, "0.3"), (awaiting, "2")):  # 2% of pot: looser than sampling's 1%
                run(f'load_tree "{initial}" full')
                run("set_accuracy " + accuracy)
                run("go")
                run("wait_for_solver")
                run(f'dump_tree "{mid}" lossless')
                check(saved_mode(mid) == 0, "legacy saves and loose targets stay dense on an unrestricted go")
            run(f'load_tree "{sampled}" full')
            run("set_accuracy 0")
            steps(11)
            run("set_dcfr 1.3 0 2 .5 50")
            run(f'dump_tree "{mid}" lossless')
            check(saved_mode(mid) == 0, "changing discount parameters ends the sampled trajectory")
            if len(results) == 2:
                check(max(abs(a - b) for a, b in zip(*results)) < .01,
                      "CPU and GPU agree on the sampled flop strategy after the reset")
    finally:
        u.close()


def check_wide_ranges_gpu(exe):
    """Full ranges (1,128 hands a side on a turn board): the fused river kernels take them where a round's channel fits
    the work-group memory as packed (the boards' own prefix slots), not by the most a range could take, which sent
    two-bet and bet/check rivers past 1,010 hands (942 on an RX 9060 XT) level by level. The GPU matches the CPU."""
    u = Upi(exe)
    try:
        if "v4_gpu," not in u.cmd("list_algorithms"):
            return
        full = ("22+,A2s+,K2s+,Q2s+,J2s+,T2s+,92s+,82s+,72s+,62s+,52s+,42s+,32s,"
                "A2o+,K2o+,Q2o+,J2o+,T2o+,92o+,82o+,72o+,62o+,52o+,42o+,32o")
        # Smart rivers: two bet sizes where the line has them, the shapes river_two_bets and river_bet_check take
        for cmd in ("set_board Kh9h4h2c", "set_pot 0 0 100", "set_eff_stack 400", "set_range OOP " + full,
                    "set_range IP " + full, "add_line 0 0 25 75 200 400", "add_line 0 0 0 25 75 200 400",
                    "add_line 50 150 400", "add_line 0 50 150 400", "set_pruning off", "set_accuracy 0",
                    "set_avg_delay 4"):
            assert "ERROR" not in u.cmd(cmd), cmd

        # Two iterations: both players' EVs, best responses and the exploitability, which a river pass computed wrong
        # would move; past a few, full ranges' near-indifferent hands make the devices' roundings drift apart.
        def run(algorithm):
            assert "ok!" in u.cmd("set_algorithm " + algorithm)
            assert "ok!" in u.cmd("build_tree smart_rivers")
            u.solver_msgs.clear()
            u.cmd("go 2 steps")
            u.cmd("wait_for_solver")
            return [float(line.split(": ")[1]) for line in u.cmd("calc_results").splitlines()
                    if line.split(":")[0] in ("EV OOP", "EV IP", "OOP's MES", "IP's MES", "Exploitable for")], \
                list(u.solver_msgs)

        gpu, cpu = run("v4_gpu"), run("auto")
        check(["SOLVER: device gpu"] in gpu[1] and len(gpu[0]) == len(cpu[0]) == 5 and
              all(abs(a - b) <= 1e-3 + 2e-4 * abs(b) for a, b in zip(gpu[0], cpu[0])),
              f"full ranges, their river bets and raises fused on the GPU: the CPU's results ({gpu[0]} vs {cpu[0]})")
    finally:
        u.close()


def check_metal_resume_memory(exe):
    setup = ["set_threads 1", "small_strats off", "set_algorithm auto", "set_accuracy 0", "set_info_freq 100",
             "set_outcome_tables fast", "set_board Ah3cQd", "set_range OOP KK,JJ,87s,AKs",
             "set_range IP QQ,TT,AQs,KQs", "set_pot 0 0 100", "set_eff_stack 300", "set_isomorphism 1 1",
             "add_line 0 30 90", "add_line 0 0 30", "add_line 0 0 0 35 110", "add_line 0 0 0 0 10",
             "add_line 0 0 0 0 30", "add_line 0 0 0 0 65", "add_line 0 0 0 0 0 50 120", "build_tree smart_rivers"]

    def resume(steps, free_mb, algorithm, threads=1, refuse=False):
        env = dict(os.environ, WSOLVER_FREE_MB=str(free_mb))
        env.pop("WSOLVER_HYBRID", None)
        env.pop("WSOLVER_HYBRID_FLOAT_REFUSED", None)
        if refuse:
            env["WSOLVER_HYBRID_FLOAT_REFUSED"] = "1"
        commands = [*setup, f"go {steps} steps", "wait_for_solver", f"set_threads {threads}",
                    "set_algorithm " + algorithm,
                    "set_info_freq 1", "go 4 steps", "wait_for_solver", "echo RESUMED", "show_iters",
                    "show_strategy r:0:c", "show_strategy r:0:c:c:7d:c", "calc_results", "exit"]
        out = subprocess.run([exe], input="\n".join(commands) + "\n", text=True, capture_output=True,
                             env=env, check=True, timeout=120).stdout
        before, marker, snapshot = out.partition("RESUMED\n")
        assert marker and "ERROR" not in out and snapshot.startswith(str(steps + 4) + "\n"), out
        return [line for line in before.splitlines() if line.startswith("SOLVER: device")], snapshot

    gpu = "SOLVER: device gpu"
    hybrid = "SOLVER: device hybrid"
    # 28 MiB fits the workspace and a sparse checkpoint, but not a dense copy.
    regular, expected = resume(48, 1024, "v4_metal")
    compact, actual = resume(48, 28, "v4_metal")
    check(regular == [gpu], "the reference continuation uses Metal")
    # Small trees use calloc. Some allocators (including ASan's) cannot
    # share this block with Metal. Check both fallback paths in that case.
    if len(compact) == 1 and "Metal cannot share the published strategy storage" in compact[0]:
        _, ref = resume(48, 1024, "v4_hybrid")
        check(compact[0].startswith(hybrid) and actual == ref, "unshareable sums resume exactly on both devices")
        fallback, actual = resume(48, 28, "v4_metal", threads=4, refuse=True)
        _, ref = resume(48, 1024, "auto", threads=4)
        check(len(fallback) == 1 and fallback[0].startswith("SOLVER: device cpu") and actual == ref,
              "unshareable sums with a refused hybrid resume exactly on CPU")
        return
    check(compact == [gpu] and actual == expected,
          f"the sparse checkpoint matches ordinary Metal at the flop, turn and root ({compact})")
    both, _ = resume(48, 28, "v4_metal", threads=4)
    check(len(both) == 1 and both[0].startswith(hybrid), f"the multithreaded fallback still uses both devices ({both})")
    retry, actual = resume(48, 28, "v4_metal", threads=4, refuse=True)
    check(retry == [gpu] and actual == expected, f"a refused hybrid retries the sparse checkpoint ({retry})")
    _, expected = resume(1, 1024, "auto")
    fallback, actual = resume(1, 28, "v4_metal")
    check(fallback == [gpu, "SOLVER: device cpu (GPU ran out of memory)"] and actual == expected,
          f"an overflowing checkpoint resumes exactly on CPU ({fallback})")


def check_solve_device(exe):
    u = Upi(exe)
    try:
        if "v4_gpu," not in u.cmd("list_algorithms"):
            check("algorithm:auto" in u.cmd("show_settings"), "CPU is the default without a GPU")
            check(u.cmd("set_algorithm v4_gpu").startswith("ERROR"), "unavailable GPU refused")
            return

        setup = ("set_board Kh9h4h2c", "set_pot 0 0 100", "set_eff_stack 400",
                 "set_range OOP 99+,ATs+,AKo", "set_range IP 77+,KTs+,AQo+",
                 "add_line 0 50 50 120", "add_line 50 150 400", "set_pruning off",
                 "set_accuracy 0", "set_avg_delay 4")
        for cmd in setup:
            assert "ERROR" not in u.cmd(cmd), cmd

        def wait_for_iterations(minimum):
            deadline = time.monotonic() + 10
            while int(u.cmd("show_iters")) < minimum:
                if time.monotonic() >= deadline:
                    raise AssertionError(f"solver did not reach iteration {minimum}")
                time.sleep(0.002)

        def run(algorithm=None):
            if algorithm:
                assert "ok!" in u.cmd("set_algorithm " + algorithm)
            assert "ok!" in u.cmd("build_tree")
            u.solver_msgs.clear()
            u.cmd("go 8 steps")
            u.cmd("wait_for_solver")
            assert u.cmd("show_iters") == "8"
            return floats(u.cmd("show_strategy r:0"))

        # Metal is the default where it is; a discrete GPU (CUDA, OpenCL) is chosen explicitly
        settings = [line.strip() for line in u.cmd("show_settings").splitlines()]
        gpu_default = "algorithm:v4_metal" in settings or "algorithm:v4_gpu" in settings
        if "algorithm:v4_metal" in settings:
            check_metal_resume_memory(exe)
        gpu = run() if gpu_default else run("v4_gpu")
        check(["SOLVER: device gpu"] in u.solver_msgs,
              "a fresh postflop solve runs on the GPU" + (" by default" if gpu_default else ""))
        cpu = run("auto")
        check(["SOLVER: device gpu"] not in u.solver_msgs, "explicit CPU selection runs on CPU")
        check(len(cpu) == len(gpu) and max(abs(a-b) for a, b in zip(cpu, gpu)) < 0.002,
              "GPU turn strategies match CPU through symmetry and average reset")
        u.cmd("set_info_freq 1")
        check(run("v4_gpu") == gpu, "checking exploitability every step preserves the accepted GPU iterations")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gpu.cfr")
            check("ok!" in u.cmd("dump_tree " + path + " lossless") and
                  "ok!" in u.cmd("load_tree " + path) and floats(u.cmd("show_strategy r:0")) == gpu,
                  "lossless save and lazy load retain GPU strategies")
            u.cmd("go")
            wait_for_iterations(9)
            u.cmd("hold")
            tick = int(u.cmd("show_iters"))
            edited = " ".join(["1"] * 1326 + ["0"] * 1326)
            assert tick > 8 and "ok!" in u.cmd("set_strategy r:0 " + edited)
            snapshot = os.path.join(tmp, "edited.cfr")
            assert "ok!" in u.cmd("dump_tree " + snapshot + " lossless")
            u.cmd("release")
            wait_for_iterations(tick + 3)
            u.cmd("stop")
            remaining = int(u.cmd("show_iters")) - tick
            live = u.cmd("show_strategy r:0:c:b50")
            assert remaining > 0 and not live.startswith("ERROR") and "ok!" in u.cmd("load_tree " + snapshot)
            u.cmd(f"go {remaining} steps")
            u.cmd("wait_for_solver")
            check(u.cmd("show_strategy r:0:c:b50") == live,
                  "the GPU refreshes reach after a live edit exactly as it does on reload")
            tick = int(u.cmd("show_iters"))
            u.solver_msgs.clear()
            u.cmd("go")
            wait_for_iterations(tick + 1)
            u.cmd("hold")
            u.cmd("lock_node r:0")
            locked = u.cmd("show_strategy r:0")
            tick = int(u.cmd("show_iters"))
            u.cmd("release")
            wait_for_iterations(tick + 1)
            u.cmd("stop")
            check(["SOLVER: device gpu"] in u.solver_msgs and
                  any(m[0].startswith("SOLVER: device cpu") for m in u.solver_msgs) and
                  u.cmd("show_strategy r:0") == locked, "a live lock switches the GPU to CPU and preserves its strategy")
            u.cmd("unlock_node r:0")
            tick = int(u.cmd("show_iters"))
            u.cmd("set_algorithm auto")
            u.cmd("go 1 steps")
            u.cmd("wait_for_solver")
            check(int(u.cmd("show_iters")) == tick + 1, "continue a GPU save on CPU")

        for cmd in ("clear_lines", "set_board Js8h4d7c", "set_eff_stack 240", "set_avg_delay 0",
                    "set_first_iteration_player IP", "set_range OOP 22+,AJs:0.4,AKo",
                    "set_range IP 22+,T9s:0.7,AQo", "add_line 0 0 100", "add_line 0 0 0 100",
                    "add_line 30 30 90 240", "add_line 30 30 30 90 240", "add_line 0 40 40", "add_line 240"):
            assert "ERROR" not in u.cmd(cmd), cmd

        def strategies(algorithm, paths, steps=4):
            u.solver_msgs.clear()
            for cmd in ("set_algorithm " + algorithm, "build_tree", "set_rake .05 10", "set_accuracy 0",
                        "set_info_freq 2", f"go {steps} steps", "wait_for_solver"):
                assert "ERROR" not in u.cmd(cmd), cmd
            if algorithm == "v4_gpu":
                assert ["SOLVER: device gpu"] in u.solver_msgs
            return [floats(u.cmd("show_strategy " + path)) for path in paths]

        def compare_strategies(paths, message, steps=4):
            reference = strategies("auto", paths, steps)
            actual = strategies("v4_gpu", paths, steps)
            check(all(len(x) == len(y) and max(abs(a - b) for a, b in zip(x, y)) < .002
                      for x, y in zip(reference, actual)), message)

        compare_strategies(("r:0", "r:0:c:c:2c", "r:0:c:c:2c:b100", "r:0:b30:c:2c:b90"),
                           "raked river bets and raises match CPU with IP updating first")
        assert "ok!" in u.cmd("set_range OOP " + " ".join(["1"] * 1326))
        compare_strategies(("r:0", "r:0:c:c:2c", "r:0:c:c:2c:b100", "r:0:b30:c:2c:b90"),
                           "a full OOP range matches CPU through both GPU river passes")
        assert "ok!" in u.cmd("set_range OOP 22+,AJs:0.4,AKo")
        for cmd in ("clear_lines", "set_board Js8h4d7c2s", "add_line 0 60"):
            assert "ERROR" not in u.cmd(cmd), cmd
        for first in ("OOP", "IP"):
            u.cmd("set_first_iteration_player " + first)
            compare_strategies(["r:0:c", "r:0:c:b60"], f"river bet/check and call/fold match CPU with {first} first")
        assert "ok!" in u.cmd("add_line 0 60 180")
        for first in ("OOP", "IP"):
            u.cmd("set_first_iteration_player " + first)
            compare_strategies(["r:0:c", "r:0:c:b60", "r:0:c:b60:b180"],
                               f"river bet/check with a raise matches CPU at all three decisions with {first} first")

        for cmd in ("clear_lines", "set_board Js8h4d7c", "add_line 0 0 0 50 240", "add_line 0 0 0 240",
                    "add_line 0 0 20 65 240", "add_line 0 0 20 240"):
            assert "ERROR" not in u.cmd(cmd), cmd
        river = "r:0:c:c:2s"
        branches = (":c", ":c:b240", ":c:b50", ":c:b50:b240", ":b20", ":b20:b240", ":b20:b65", ":b20:b65:b240")
        for first in ("OOP", "IP"):
            u.cmd("set_first_iteration_player " + first)
            compare_strategies([river + branch for branch in branches],
                               f"both river sizes and the response to a small raise match CPU with {first} first")

        # The 2h span on the 2s river has two batches of four for OOP and one more hand for IP.
        # Also cover cards in a single hand and board cards in no hands (#728).
        assert "ok!" in u.cmd("set_range OOP AcAs,AhAd,KhKd,QhQd,6c6s,5c5h,3c3d,9c9d,"
                              "2h3h,2h4h,2h5h,2h6h,2h7h,2h9h,2hTh,2hQh")
        assert "ok!" in u.cmd("set_range IP AcAs,KhKd,6c6s,2h3h,2h4h,2h5h,2h6h,2h7h,2h9h,2hTh,2hQh,2hKh,"
                              "9c7d,9c3c,9cTc,9cAc,9c6s,9cAh,9cQd,9c7s")
        compare_strategies([river + branch for branch in branches],
                           "mixed card counts give the CPU's strategies at both river sizes and after raises")

        # On the 2s river one opponent scan ends on a batch boundary and the other
        # has a single hand left. Both must carry the preceding batches' mass (#738).
        board = {"Js", "8h", "4d", "7c", "2s"}
        live = [h for h in hand_order(u) if h[:2] not in board and h[2:] not in board]
        # Check the first strategy update on every fourth hand. This range already
        # diverges between devices on step three. Check four steps on a different mix.
        for stride, steps in ((4, 2), (3, 4)):
            for player, count in (("OOP", 256), ("IP", 257)):
                hands = live[::stride][:count]
                assert len(hands) == count
                assert "ok!" in u.cmd(f"set_range {player} " + ",".join(hands))
            compare_strategies([river + branch for branch in branches],
                               f"river showdown scans match CPU with 256 and 257 live hands at step {steps}", steps)
        assert "ok!" in u.cmd("set_range OOP 22+,AJs:0.4,AKo")
        assert "ok!" in u.cmd("set_range IP 22+,T9s:0.7,AQo")

        for cmd in ("clear_lines", "set_board Js8h4d7c", "add_line 0 0 50 240", "add_line 0 0 0 50 240",
                    "add_line 10 10 40 90 240"):
            assert "ERROR" not in u.cmd(cmd), cmd
        river = "r:0:c:c:2s"
        both_sides = [river + path for path in ("", ":b50", ":b50:b240", ":c", ":c:b50", ":c:b50:b240")]
        facing = "r:0:b10:c:2s:b40"
        ladder = [facing, facing + ":b90", facing + ":b90:b240"]
        for first in ("OOP", "IP"):
            u.cmd("set_first_iteration_player " + first)
            compare_strategies(both_sides + ladder, f"raised river rounds and reraises match CPU with {first} first")

        for cmd in ("clear_lines", "set_board Js8h4d", "add_line 0 0 0 0 100", "add_line 0 0 0 0 0 100",
                    "add_line 60", "add_line 240"):
            assert "ERROR" not in u.cmd(cmd), cmd
        compare_strategies(("r:0", "r:0:c:c:2c:c:c:3h", "r:0:c:c:2c:c:c:3h:b100"),
                           "compiled flop checkdowns and river actions preserve both public-card blockers")
        for cmd in ("clear_lines", "add_line 240", "add_line 60 240", "add_line 100 240", "add_line 0 240",
                    "add_line 0 60 240", "add_line 0 100 240", "add_line 0 0 90 240"):
            assert "ERROR" not in u.cmd(cmd), cmd
        compare_strategies(("r:0", "r:0:b100:b240", "r:0:c:b60:b240", "r:0:c:c:2c:b90"),
                           "grouped flop and turn all-ins preserve each betting line's strategy")
        for cmd in ("build_tree", "set_info_freq 1", "set_accuracy 1000", "go 10 steps", "wait_for_solver"):
            assert "ERROR" not in u.cmd(cmd), cmd
        stopped = u.cmd("show_strategy r:0")
        reported = u.cmd("calc_results")
        u.cmd("clear_cache")
        check(u.cmd("calc_results") == reported, "the GPU's accuracy stop reports the exact published strategy")
        assert u.cmd("show_iters") == "1"
        for cmd in ("build_tree", "set_accuracy 0", "go 1 steps", "wait_for_solver"):
            assert "ERROR" not in u.cmd(cmd), cmd
        check(u.cmd("show_strategy r:0") == stopped, "stopping at accuracy publishes only the checked iteration")
        # 33 and 35 hands leave different partial groups on Metal. The six flop all-ins also
        # leave a partial batch of betting lines. The turn uses byte counts, the flop shorts.
        for cmd in ("set_range OOP AA,KK,QQ,TT,99,7s6s,7h6h,2c2s",
                    "set_range IP KK,QQ,TT,99,77,AcAh,AdAs,AcAs,AcAd,2c2d"):
            assert "ok!" in u.cmd(cmd), cmd
        compare_strategies(("r:0", "r:0:b240", "r:0:c:b100:b240", "r:0:c:c:2c:b90", "r:0:c:c:2c:b90:b240"),
                           "partial all-in batches on flop and turn match CPU with unequal ranges")
        for cmd in ("clear_lines", "set_board 7s7h7d2c", "set_range OOP 22+,A2s+,K2s+,Q2s+,A2o+,K9o+",
                    "set_range IP " + " ".join(["1"] * 1326), "add_line 0 0 0 100", "add_line 0 0 100"):
            assert "ok!" in u.cmd(cmd), cmd
        compare_strategies(("r:0:c:c:7c", "r:0:c:c:7c:b100", "r:0:c:c:7c:c"),
                           "tied hands and blocked cards agree through a wide river bet and response")
    finally:
        u.close()


def check_hybrid(exe):
    """v4_hybrid (#582, #589): the GPU and the CPU each solve some of a flop tree's turn subtrees."""
    probe = Upi(exe)
    try:
        available = "v4_hybrid," in probe.cmd("list_algorithms")
    finally:
        probe.close()
    if not available:
        print("[hybrid] skipped: no GPU")
        return
    print("[hybrid]")

    def solve(gos, algorithm="v4_hybrid", share="0.5", storage="off", board="Ah3cQd",
              lines=("0 30 90", "0 0 0 0 10", "0 0 0 0 30", "0 0 0 0 65"), limit=None, float_refused=False,
              profile=False):
        env = dict(os.environ)
        env.pop("WSOLVER_HYBRID", None)
        env.pop("WSOLVER_METAL_INDEX_LIMIT", None)
        env.pop("WSOLVER_HYBRID_FLOAT_REFUSED", None)
        env.pop("WSOLVER_GPU_PROFILE", None)
        if profile:
            env["WSOLVER_GPU_PROFILE"] = "1"  # each GPU command timed alone
        if float_refused:
            env["WSOLVER_HYBRID_FLOAT_REFUSED"] = "1"  # as a float32 tree past the GPU's working set (#713)
        if share:
            env["WSOLVER_HYBRID"] = share   # a fixed share: the same split in every solve
        if limit:
            env["WSOLVER_METAL_INDEX_LIMIT"] = limit  # Metal's 32-bit offsets, made small (#636)
        u = Upi(exe, env)
        try:
            def run(command):
                reply = u.cmd(command)
                assert not reply.startswith("ERROR"), (command, reply)
                return reply
            for command in (*(["set_algorithm " + algorithm] if algorithm else []), "set_threads 4", "small_strats " + storage,
                            "set_board " + board, "set_pot 0 0 100", "set_eff_stack 300",
                            "set_range OOP KK,JJ,87s,AQs,98s,TT,44,22,AKo,KQs,T9s",
                            "set_range IP 99,77,TT,AQs,KJs,55,66,ATo,QJs,A5s",
                            *("add_line " + line for line in lines), "build_tree smart_rivers", "set_info_freq 5",
                            "set_accuracy 0"):
                run(command)
            for go in gos:
                run(go)
                run("wait_for_solver")
            reports = [float(line.split(": ")[1]) for block in u.solver_msgs for line in block
                       if line.startswith("Exploitable for:")]
            measured = float(next(line for line in run("calc_results").splitlines()
                                  if line.startswith("Exploitable for:")).split(": ")[1])
            devices = [block[0] for block in u.solver_msgs if block and block[0].startswith("SOLVER: device")]
            return {"reports": reports, "measured": measured, "devices": devices,
                    "strategy": run("show_strategy r:0:c")}
        finally:
            u.close()

    one = solve(["go 20 steps"])
    check(any(d.startswith("SOLVER: device hybrid") for d in one["devices"]), f"a flop tree solves on both ({one['devices']})")
    check(abs(one["reports"][-1] - one["measured"]) <= 1e-4 * max(1.0, one["measured"]),
          f"the last report, measured on both devices, is the published tree's ({one['reports'][-1]} vs {one['measured']})")
    two = solve(["go 10 steps", "go 10 steps"])
    check(two["strategy"] == one["strategy"],
          "10 + 10 steps continue exactly where 20 are: the rows go back to the tree and up again unchanged")
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        # WSOLVER_GPU_PROFILE runs the device's plans command by command: the same work in the same order, so the same
        # solve. Its reports took the last plan's values for all four of theirs until a copy waited for its own plan.
        profiled = solve(["go 20 steps"], profile=True)
        check(profiled["reports"] == one["reports"] and profiled["strategy"] == one["strategy"],
              f"profiled, the same solve and reports ({profiled['reports']} vs {one['reports']})")
    cpu = solve(["go 20 steps"], algorithm="auto", share=None)
    check(not any("hybrid" in d for d in cpu["devices"]) and abs(one["measured"] - cpu["measured"]) <= 0.1 * cpu["measured"],
          f"it converges like the CPU ({one['measured']:.4f} vs {cpu['measured']:.4f} after 20 iterations)")
    sixteen = solve(["go 20 steps"], storage="on")
    check(any(d.startswith("SOLVER: device hybrid") for d in sixteen["devices"]) and
          abs(sixteen["reports"][-1] - sixteen["measured"]) <= 1e-3 * max(1.0, sixteen["measured"]),
          f"on 16-bit rows too ({sixteen['reports'][-1]} vs {sixteen['measured']})")
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        # Metal's share of a 16-bit tree (#713) is solved in its words throughout, from the tree's rows decoded node by
        # node, and written back into them (re-quantized: 10 + 10 steps are close to 20, not the same)
        sixteen_two = solve(["go 10 steps", "go 10 steps"], storage="on")
        check(all(d.startswith("SOLVER: device hybrid") for d in sixteen_two["devices"]) and
              abs(sixteen_two["measured"] - sixteen["measured"]) <= 0.1 * sixteen["measured"] and
              abs(sixteen["measured"] - cpu["measured"]) <= 0.1 * cpu["measured"],
              f"16-bit rows on both: 10 + 10 steps go on from the tree's rows, and it converges like the CPU "
              f"({sixteen_two['measured']:.4f}, {sixteen['measured']:.4f} vs {cpu['measured']:.4f})")
        # A fresh float32 tree both cannot take, under small_strats auto: made 16-bit for them, as a tree built so
        switched = solve(["go 20 steps"], storage="auto", float_refused=True)
        check(switched["devices"] == ["SOLVER: device hybrid (GPU 50%)"] and switched["strategy"] == sixteen["strategy"],
              f"a float32 tree the hybrid cannot take becomes 16-bit under small_strats auto, and solves as one built "
              f"16-bit ({switched['devices']})")
        # ... and back to float32 when the 16-bit one is not taken either (the index limit below holds for both)
        refused = solve(["go 4 steps"], storage="auto", limit="1000")
        refused_off = solve(["go 4 steps"], storage="off", limit="1000")
        check(refused["devices"] == ["SOLVER: device cpu (tree exceeds Metal index limits)"] and
              refused["strategy"] == refused_off["strategy"],
              f"neither taken: the CPU on float32 rows, as before ({refused['devices']})")
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        # Metal's 32-bit offsets (#636), put lower with WSOLVER_METAL_INDEX_LIMIT so that this tree meets them: 35,730
        # nodes x a stride of 64 is 2,286,720, its rows 875,423 floats; the hybrid's values and reaches at 50% are under
        # 400,000, the whole tree's under 800,000. The limit is on what the device indexes, not on nodes x stride.
        wide = solve(["go 20 steps"], limit="2000000")
        whole_wide = solve(["go 2 steps"], algorithm="v4_metal", share=None, limit="2000000")
        check(wide["devices"] == ["SOLVER: device hybrid (GPU 50%)"] and wide["strategy"] == one["strategy"] and
              whole_wide["devices"] == ["SOLVER: device gpu"],
              f"nodes x stride past the index limit, the rows, values and reaches within it: both solve on the GPU, the "
              f"hybrid as without the limit ({wide['devices']}, {whole_wide['devices']})")
        # Under 600,000 floats: rows past it are the CPU's, and the GPU takes more of the subtrees before it.
        low = solve(["go 20 steps"], limit="600000")
        low_two = solve(["go 10 steps", "go 10 steps"], limit="600000")
        whole_low = solve(["go 2 steps"], algorithm="v4_metal", share=None, limit="600000")
        low_share = [float(d.split("GPU ")[1].split("%")[0]) for d in low["devices"] if d.startswith("SOLVER: device hybrid")]
        check(len(low_share) == 1 and 45 <= low_share[0] < 50 and low["strategy"] != one["strategy"] and
              low_two["strategy"] == low["strategy"] and
              abs(low["reports"][-1] - low["measured"]) <= 1e-4 * max(1.0, low["measured"]) and
              abs(low["measured"] - cpu["measured"]) <= 0.1 * cpu["measured"] and
              len(whole_low["devices"]) == 1 and
              whole_low["devices"][0].startswith("SOLVER: device cpu (tree exceeds Metal index limits"),
              f"rows past the index limit: the subtrees before it on the GPU, about the share asked for of the rows "
              f"({low['devices']}); 10 + 10 steps are 20, the report is the tree's, it converges like the CPU "
              f"({low['measured']:.4f} vs {cpu['measured']:.4f}); the whole tree on the CPU ({whole_low['devices']})")
        none_fit = solve(["go 2 steps"], limit="1000")
        check(none_fit["devices"] == ["SOLVER: device cpu (tree exceeds Metal index limits)"],
              f"no rows within the index limit: the CPU alone, and it says why ({none_fit['devices']})")
    # A flop-only tree has too few rows for page-aligned arrays: Metal can't bind them in place and copies them
    # (#589), so this is its copy's way to the tree and back.
    flop_only = ("300 300", "0 300 300", "0 0 0 0 0 0")
    small = solve(["go 20 steps"], lines=flop_only)
    small_two = solve(["go 10 steps", "go 10 steps"], lines=flop_only)
    small_cpu = solve(["go 20 steps"], algorithm="auto", share=None, lines=flop_only)
    check(any(d.startswith("SOLVER: device hybrid") for d in small["devices"]) and
          small_two["strategy"] == small["strategy"] and
          abs(small["reports"][-1] - small["measured"]) <= 1e-4 * max(1.0, small["measured"]) and
          abs(small["measured"] - small_cpu["measured"]) <= 0.1 * small_cpu["measured"],
          f"a tree of few rows: 10 + 10 steps are 20, the report is the tree's, and it converges like the CPU "
          f"({small['reports'][-1]} / {small['measured']} vs {small_cpu['measured']})")
    auto = solve(["go 6 steps"], share=None)
    check(any(d.startswith("SOLVER: device hybrid (GPU ") for d in auto["devices"]),
          f"without a fixed share it picks one ({auto['devices']})")
    turn = solve(["go 4 steps"], board="Ah3cQd7s", lines=("0 30 90", "0 0 30"))
    check(turn["devices"][:1] == ["SOLVER: device cpu (only flop trees solve on both)"],
          f"a turn tree solves on the CPU ({turn['devices']})")
    # A flop tree the GPU alone cannot take (here its 16-bit rows; on a 16 GB M4, HUNL SRP Medium's memory) solves on
    # both as v4_hybrid would, not on the CPU alone; any other tree on the CPU, as before. 10 steps: before a timed share.
    gpu16 = solve(["go 10 steps"], algorithm="v4_gpu", share=None, storage="on")
    hybrid16 = solve(["go 10 steps"], share=None, storage="on")
    turn16 = solve(["go 4 steps"], algorithm="v4_gpu", share=None, storage="on", board="Ah3cQd7s", lines=("0 30 90", "0 0 30"))
    check(len(gpu16["devices"]) == 1 and gpu16["devices"][0].startswith("SOLVER: device hybrid (GPU ") and
          "; the GPU alone: 16-bit storage requires CPU" in gpu16["devices"][0] and
          gpu16["strategy"] == hybrid16["strategy"] and
          turn16["devices"] == ["SOLVER: device cpu (16-bit storage requires CPU: the tree is too large for the GPU, "
                                "or small_strats is on)"],
          f"the GPU algorithm's 16-bit flop tree solves on both, as v4_hybrid's; a 16-bit turn tree on the CPU "
          f"({gpu16['devices']}, {turn16['devices']})")
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        # Apple Silicon's default (#589): a flop tree on both, any other tree on the GPU; set_algorithm, even
        # v4_metal, then applies to every tree
        default = solve(["go 4 steps"], algorithm=None, share=None)
        chosen = solve(["go 4 steps"], share=None)
        default_turn = solve(["go 4 steps"], algorithm=None, share=None, board="Ah3cQd7s", lines=("0 30 90", "0 0 30"))
        metal = solve(["go 4 steps"], algorithm="v4_metal", share=None)
        check(default["devices"][:1] == chosen["devices"][:1] == ["SOLVER: device hybrid (GPU 75%)"] and
              default["strategy"] == chosen["strategy"] and default_turn["devices"][:1] == ["SOLVER: device gpu"] and
              metal["devices"][:1] == ["SOLVER: device gpu"],
              f"by default a flop tree solves on both and a turn tree on the GPU; v4_metal is the GPU alone "
              f"({default['devices'][:1]}, {default_turn['devices'][:1]}, {metal['devices'][:1]})")
        # and with a fixed share (#631): one timed at iterations 19-22, and carried to the next solve, changed the
        # rounding from run to run. A second solve in the process is a first one's twin.
        again = solve(["go 30 steps", "build_tree smart_rivers", "go 30 steps"], algorithm=None, share=None)
        once = solve(["go 30 steps"], algorithm=None, share=None)
        check(again["devices"] == ["SOLVER: device hybrid (GPU 75%)"] * 2 and once["devices"] == again["devices"][:1] and
              again["strategy"] == once["strategy"] and again["measured"] == once["measured"],
              f"the default's share is neither timed nor carried over: the same tree solves the same "
              f"({again['devices']}, {again['measured']} vs {once['measured']})")
        # set_algorithm v4_hybrid (the viewer's CPU and GPU together, Auto's pick of them) keeps the share too: timed
        # at iteration 20 on a 16 GB M4, HUNL SRP Medium's 16-bit share was rebuilt smaller, refused, and went on the CPU
        chosen_30 = solve(["go 30 steps"], share=None)
        check(chosen_30["devices"] == once["devices"] and chosen_30["strategy"] == once["strategy"] and
              chosen_30["measured"] == once["measured"],
              f"chosen, the hybrid's share is the default's, not timed ({chosen_30['devices']})")
        # A 0.3% target on a Smart tree: the GPU's share holds bfloat16 regrets and fp16 sums (packed, its plan's
        # offsets remapped), its reports read them, and the tree gets them back when the solve ends.
        # Both players bet on the turn. All four report passes share the reaches down to their rivers (#724).
        # Clear the cached last report so calc_results walks the published rows independently.
        env = dict(os.environ, WSOLVER_HYBRID="0.5", WSOLVER_HYBRID_DEBUG="1")
        script = ["set_algorithm v4_hybrid", "set_threads 4", "small_strats off", "set_board Ah3cQd", "set_pot 0 0 100",
                  "set_eff_stack 300", "set_range OOP KK,JJ,87s,AQs,98s,TT,44,22,AKo,KQs,T9s",
                  "set_range IP 99,77,TT,AQs,KJs,55,66,ATo,QJs,A5s", "add_line 0 30 90", "add_line 0 0 0 0 10",
                  "add_line 0 0 0 0 30", "add_line 0 0 0 0 65", "add_line 0 0 25 25 75", "add_line 0 0 0 25 25 75",
                  "build_tree smart_rivers auto_flop_order sqrt_flop_opening",
                  "set_accuracy 0.003 fraction", "set_info_freq 5", "go", "wait_for_solver", "clear_cache", "calc_results", "exit"]
        run = subprocess.run([exe], input="\n".join(script) + "\n", capture_output=True, text=True, env=env, timeout=600)
        lines = [line for line in run.stdout.splitlines() if line.startswith("Exploitable for:")]
        values = [float(line.split(": ")[1]) for line in lines]
        check("16-bit words where the solve has them" in run.stderr and len(values) >= 2 and values[-2] <= 0.3 and
              abs(values[-1] - values[-2]) <= 1e-3 * max(1.0, values[-1]),
              f"a 0.3% solve's GPU share in 16-bit words: it reaches the target, and the tree it publishes measures "
              f"what its last report did ({values[-2:]})")


def main(exe, big=False):
    check_hybrid(exe)
    check_solve_device(exe)
    check_wide_ranges_gpu(exe)
    check_flop_update_order(exe)
    check_geometric_turns(exe)
    check_prune_rare(exe)
    check_near_target_report(exe)
    check_sampled_averaging(exe)
    check_framing(exe)
    check_save_robustness(exe)
    check_tree_construction_edges(exe)
    check_compact_rows(exe)
    check_free_memory(exe)
    check_core_review(exe)
    check_exit_while_parked(exe)
    u = Upi(exe)
    try:
        print("[basics]")
        check(u.cmd("is_ready") == "is_ready ok!", "is_ready")
        order = hand_order(u)
        check(len(order) == 1326 and order[:3] == ["2d2c", "2h2c", "2h2d"] and order[-1] == "AsAh", "hand order")
        check(u.cmd("echo hello world") == "hello", "echo (first argument, like Pio)")
        check(u.cmd("bogus_command").startswith("ERROR"), "unknown command errors")
        check(u.cmd("set_board Ac Ad Ah").startswith("ERROR"), "spaced board rejected (UPI 2+)")

        print("[range text vs Pio 1326 floats]")
        r0, r1, f0 = load_fixture(u)
        u.cmd("set_range OOP " + r0)
        mine = floats(u.cmd("show_range OOP"))
        diff = max(abs(a - b) for a, b in zip(mine, f0))
        check(len(mine) == 1326 and diff < 1e-6, f"Pio range text parses to the same 1326 weights (max diff {diff})")
        # restore the exact floats
        load_fixture(u)

        if big:
            run_big_tree(u, order)
            u.cmd("small_strats auto")  # run_big_tree pins 16-bit storage; later sections use the default
        else:
            run_small_tree(u, order)

        check_calc_eq_preflop_exact(u)

        check_calc_ev_zero_reach(u)
        on_the_cpu(exe, check_union_hands)
        check_collapse_checkdowns(u)
        check_zero_sum_subset(u)
        check_outcome_tables(u)
        check_schematic_after_build(u)
        check_flop_subset_equity(u, exe)
        check_iso_symmetry(u)
        on_the_cpu(exe, check_threads_auto)
        check_output_format(u)
        check_simplify_commands(u)
        check_prune_nodes(u)

        check_force_line(u)
        check_scripts(u)
        check_global_freq(u)
        check_go_partial(u)
        check_go_limits_and_errors(u)
        check_info_freq_auto(u)
        check_setting_errors(u)
        check_mid_solve_settings(u)
        check_eliminate_path(u)
        check_set_mes_persists(u)
        check_set_equal_strats_restarts(u)
        check_rebuild_tree_restarts(u)
        check_unlock_resumes(u)
        check_report_after_edit(u)
        check_incentives_in_results(u)
        check_predictive(u)
        check_small_commands(u)

        check_hand_lines_calls(u, order)

        print("[river tree + set_mes + rake]")
        u.cmd("set_board KhQs7d4c2s")
        u.cmd("set_range OOP AA,KK,QQ,77,44,22,AK,AQ,KQ,QJs,JTs,T9s,98s,65s,A5s")
        u.cmd("set_range IP AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s")
        u.cmd("set_pot 0 0 100")
        u.cmd("set_eff_stack 200")
        u.cmd("clear_lines")
        for l in ("75 200", "0 75 200", "0 50", "75"):
            u.cmd("add_line " + l)
        u.cmd("build_tree")
        u.cmd("set_accuracy 0")
        u.cmd("go 400 steps")
        u.cmd("wait_for_solver")
        res = u.cmd("calc_results").split("\n")
        expl = float(res[4].split(": ")[1])
        check(expl < 0.05, f"river exploitability {expl:.5f}")
        # Locked nodes: a best response may not deviate there (Pio semantics, probe9).
        pure = " ".join(["1"] * 1326 + ["0"] * 1326)
        u.cmd("set_strategy r:0 " + pure)
        u.cmd("lock_node r:0")
        u.cmd("go 100 steps"); u.cmd("wait_for_solver")
        rl = u.cmd("calc_results").split("\n")
        ev_l, mes_l = float(rl[0].split(": ")[1]), float(rl[2].split(": ")[1])
        check(mes_l - ev_l < 0.3, f"locked root: OOP MES close to EV ({ev_l:.3f} vs {mes_l:.3f})")
        u.cmd("unlock_node r:0")
        u.cmd("set_mes IP")
        res2 = u.cmd("calc_results").split("\n")
        ev_ip, mes_ip = float(res2[1].split(": ")[1]), float(res2[3].split(": ")[1])
        check(abs(ev_ip - mes_ip) < 1e-3, f"after set_mes IP, IP EV equals IP MES ({ev_ip:.4f} vs {mes_ip:.4f})")
        u.cmd("set_rake 0.05 3")
        u.cmd("set_equal_strats")
        u.cmd("go 300 steps")
        u.cmd("wait_for_solver")
        res3 = u.cmd("calc_results").split("\n")
        s3 = float(res3[0].split(": ")[1]) + float(res3[1].split(": ")[1])
        check(97 - 0.01 < s3 < 100, f"with rake, EV sum below pot ({s3:.3f})")
        # Pio semantics (probe8): set_icm needs ICM points; rake and ICM are last-one-wins.
        check(u.cmd("set_icm 200 300") == "ERROR: set_icm ICM points not defined.\nset_icm ok!", "set_icm without points")
        for c in ["set_icm_point OOP 0 0", "set_icm_point OOP 200 40", "set_icm_point OOP 400 66",
                  "set_icm_point IP 0 0", "set_icm_point IP 300 52", "set_icm_point IP 500 72", "set_icm 200 300"]:
            u.cmd(c)
        icm = u.cmd("show_win_evs OOP r:0:b75:b200:c")
        check(icm != "300 -200 50" and icm.split()[1] == "-40", f"ICM payoffs ({icm})")
        u.cmd("set_rake 0.05 3")
        check(u.cmd("show_win_evs OOP r:0:b75:b200:c") == "297 -200 48.5", "set_rake turns ICM off (chips + rake)")
        u.cmd("reset_icm_tables")
        check(u.cmd("show_win_evs OOP r:0:b75:b200:c") == "297 -200 48.5", "reset_icm_tables keeps rake")
        check(u.cmd("set_icm 200 300") == "set_icm ok!", "reset tables count as defined")
        u.cmd("set_rake 0 0")
        print("[pruning (set_pruning, #51)]")
        check(u.cmd("set_pruning").startswith("ERROR"), "set_pruning needs on/off")
        check(u.cmd("set_pruning on -1").startswith("ERROR"), "negative period rejected")
        check(u.cmd("set_pruning on 8") == "set_pruning ok!", "set_pruning on 8")
        u.cmd("set_board KhQs7d4c2s")
        u.cmd("set_range OOP AA,KK,QQ,77,44,22,AK,AQ,KQ,QJs,JTs,T9s,98s,65s,A5s")
        u.cmd("set_range IP AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s")
        u.cmd("set_pot 0 0 100")
        u.cmd("set_eff_stack 200")
        u.cmd("clear_lines")
        for l in ("75 200", "0 75 200", "0 50", "75"):
            u.cmd("add_line " + l)
        u.cmd("build_tree")
        u.cmd("set_accuracy 0")
        u.cmd("go 400 steps")
        u.cmd("wait_for_solver")
        res = u.cmd("calc_results").split("\n")
        evo, evi = float(res[0].split(": ")[1]), float(res[1].split(": ")[1])
        expl = float(res[4].split(": ")[1])
        check(abs(evo + evi - 100) < 0.05, f"pruning: EV OOP + EV IP = pot ({evo:.3f} + {evi:.3f})")
        check(expl < 0.05, f"pruning: river exploitability {expl:.5f}")
        u.cmd("set_pruning off")
        print("[misc]")
        check(u.cmd("show_effective_stack") == "200", "show_effective_stack")
        memory = u.cmd("show_memory")
        values = re.fullmatch(r"Total Physical Memory: (\d+) MB\nAvailable Phys Memory: (\d+) MB", memory)
        check(values is not None, "show_memory format")
        if values:
            total, available = map(int, values.groups())
            check(0 < available <= total, "show_memory positive physical memory values")
        cats = u.cmd("show_category_names").split("\n")
        check(len(cats) == 2 and "top_pair" in cats[0], "show_category_names")
        check(len(u.cmd("show_categories KhQs7d").split("\n")[0].split()) == 1326, "show_categories")
        nuts = u.cmd("show_nuts OOP KhQs7d4c2s").split("\n")
        check(all(" - " in l for l in nuts if l), "show_nuts format")
        check(u.cmd("set_display_iso sh") == "set_display_iso ok!", "set_display_iso")
        check(u.cmd("show_node r:0").split("\n")[2] == "Ks Qh 7d 4c 2h ", "display iso swaps the shown board")
        check(u.cmd("show_board_no_iso") == "Kh Qs 7d 4c 2s ", "show_board_no_iso")
        u.cmd("reset_display_iso")

        print("[truncated saves: on-demand recalc]")
        for c in ["set_range OOP AA,KK,QQ,JJ,TT,99,AK,AQ,AJ,KQ,KJ,QJ,JT,T9", "set_range IP AA,KK,QQ,JJ,TT,99,88,AK,AQ,KQ,QJ,JT",
                  "set_board Kh9h4h", "set_pot 0 0 60", "set_eff_stack 200", "clear_lines", "add_line 20 20 60 60 200",
                  "add_line 0 20 20 60 60", "add_line 0 0 40", "set_rake 0 0", "build_tree", "go 100 steps", "wait_for_solver"]:
            u.cmd(c)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "noturns.cfr")
            u.cmd(f'dump_tree "{path}" no_turns'); u.cmd("free_tree"); u.cmd(f'load_tree "{path}"')
            check("INCOMPLETE_TREE" in u.cmd("show_node r") and "FAST_LOAD" in u.cmd("show_node r"), "truncated load flags")
            check(u.cmd("rebuild_tree").endswith("please call load_all_nodes"), "rebuild_tree needs load_all_nodes")
            st = [floats(l) for l in u.cmd("show_strategy r:0:c:c:2c").split("\n")]
            check(any(x > 0 for l in st for x in l), "missing turn re-solved on demand")
            check("ALREADY_RECALCED" in u.cmd("show_node r:0:c:c:2c"), "ALREADY_RECALCED flag")
            check(float(u.cmd("explo_partial r:0:c:c:2c")) < 0.06, "recalc reaches recalc accuracy (0.1% pot)")

        print("[preflop tree]")
        for c in ["set_range OOP QQ+,AKs,AKo,KQs", "set_range IP QQ+,AK,AQs,KQs,JTs", "set_pot 10 5 0",
                  "set_eff_stack 1000", "clear_preflop_lines", "add_preflop_line 25 25", "add_preflop_line 25 100 100",
                  "set_rake 0 0"]:
            u.cmd(c)
        check(u.cmd("build_preflop_tree") == "build_preflop_tree ok!", "build_preflop_tree")
        counts = u.cmd("node_count")
        check("ROOT: 1\n  FLOP  1\n  TURN  0\n  RIVER 0" in counts,
              "preflop node_count classifies wrapper root correctly")
        n0 = u.cmd("show_node r:0").split("\n")
        check(n0[1] == "IP_DEC" and n0[2] == "---" and n0[3] == "10 5 0 ", "SB (IP) acts first preflop, board ---")
        check(u.cmd("show_node r:0:b25:c").split("\n")[1] == "END_NODE", "pure preflop exit is END_NODE")
        u.cmd("reset_subset")
        u.cmd("add_to_subset 1 As Ks Qs")
        u.cmd("add_to_subset 0.5 7c 7d 2h")
        check(u.cmd("show_subset").endswith("2 flops total"), "show_subset")
        for exit_id, pot, stack, lines in [("r:0:b25:c", "0 0 50", 975, ["0 25 25", "25 75 75"]),
                                           ("r:0:b25:b100:c", "0 0 200", 900, ["0 100 100"]),
                                           ("r:0:c:c", "0 0 20", 990, ["0 10 10"])]:
            u.cmd("clear_lines"); u.cmd("set_pot " + pot); u.cmd(f"set_eff_stack {stack}")
            for l in lines:
                u.cmd("add_line " + l)
            check(u.cmd("add_schematic_tree " + exit_id) == "add_schematic_tree ok!", f"add_schematic_tree {exit_id}")
        check(u.cmd("add_all_flops") == "add_all_flops ok!", "add_all_flops")
        kids = u.cmd("show_children r:0:b25:c")
        check("r:0:b25:c:AsKsQs" in kids and "r:0:b25:c:7c7d2h" in kids, "flop children named by subset tokens")
        check(u.cmd("show_node r:0:b25:c:AsKsQs").split("\n")[3] == "0 0 50 ", "postflop subtree uses the schematic pot")
        check(u.cmd("show_win_evs IP r:0:f") == "-5 -5 -5", "preflop fold payoff (whole hand)")
        check(u.cmd("show_win_evs OOP r:0:b25:c:AsKsQs:c:c:2c:c:c:2d:c:c") == "50 0 25", "postflop payoff (schematic-relative)")
        u.cmd("set_accuracy 0"); u.cmd("go 300 steps"); u.cmd("wait_for_solver")
        res = u.cmd("calc_results").split("\n")
        evo, evi, ex = (float(res[k].split(": ")[1]) for k in (0, 1, 4))
        # Schematic pots are literal (Pio semantics): their dead money is free money, so EVs are not
        # zero-sum here. Values verified against Pio 3.10.1 (MES 95.42 / 107.74 after 2000 steps).
        check(ex < 0.05 and abs(evo - 95.49) < 0.5 and abs(evi - 107.67) < 0.5,
              f"preflop solve ({evo:.3f}/{evi:.3f}), explo {ex:.4f}")
        pp = u.cmd("show_strategy_pp r:0").split("\n")
        check(len(pp) == 169 and pp[0].startswith("AA : "), "preflop show_strategy_pp by class")
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "pf.cfr")
            s_before = u.cmd("show_strategy r:0:b25:c:7c7d2h")
            u.cmd(f'dump_tree "{path}" lossless'); u.cmd("free_tree")
            check(u.cmd(f'load_tree "{path}"') == "load_tree ok!", "load preflop tree")
            check(u.cmd("show_strategy r:0:b25:c:7c7d2h") == s_before, "preflop tree strategies survive save/load")

        print("[pure preflop exit: exact equity at all-in terminals]")
        u.cmd("set_range OOP AA")
        u.cmd("set_range IP KK")
        u.cmd("set_pot 10 5 0")
        u.cmd("set_eff_stack 25")
        u.cmd("clear_preflop_lines")
        u.cmd("add_preflop_line 25 25")
        u.cmd("build_preflop_tree")
        # The exit r:0:b25:c is a preflop all-in showdown (END_NODE): EV per hand must equal
        # pot * equity - investment = 50 * eq - 25, with eq the exact table-based equity.
        eq_aa = floats(u.cmd("calc_eq_preflop OOP").split("\n")[0])[0]  # class AA
        evs = floats(u.cmd("calc_ev OOP r:0:b25:c").split("\n")[0])
        aa_idx = [i for i, h in enumerate(order) if h[0] == "A" and h[2] == "A"]
        ev_aa = sum(evs[i] for i in aa_idx) / len(aa_idx)
        check(abs(ev_aa - (50 * eq_aa - 25)) < 0.05,
              f"preflop all-in exit EV {ev_aa:.4f} == 50*{eq_aa:.6f}-25 = {50*eq_aa-25:.4f}")
        u.cmd("set_accuracy 0")
        u.cmd("go 50 steps")
        u.cmd("wait_for_solver")
        res = u.cmd("calc_results").split("\n")
        ex = float(res[4].split(": ")[1])
        check(ex < 0.05, f"pure preflop all-in tree converges (explo {ex:.4f})")

        check_legacy_params(u)  # last: it defines ICM points, which (as in Pio) stay defined
    finally:
        u.close()
    print()
    if FAILS:
        print(f"FAILED ({len(FAILS)}):")
        for f in FAILS:
            print("  -", f)
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sys.exit(main(args[0] if args else "./solver", big="--big" in sys.argv))
