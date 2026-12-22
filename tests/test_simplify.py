#!/usr/bin/env python3
"""tools/simplify.py and tools/simplify_batch.py: protocol rules, flop lines, textures, profile picks, and a
tiny end-to-end batch (one board, river-only tree) through the solver."""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import simplify as S  # noqa: E402
import simplify_batch as B  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok: " if cond else "  FAIL: ") + msg)
    if not cond:
        FAILS.append(msg)


def test_rules():
    print("[protocol rules]")
    b = ["Ks", "7d", "2c"]
    check(S.previous_street_line("r:0:c:b33:b80:c:Qh") == "aggressor", "x, bet, raise, call: OOP raised -> aggressor")
    check(S.previous_street_line("r:0:c:b33:c:Qh") == "caller", "x, bet, call: OOP called -> caller")
    check(S.previous_street_line("r:0:c:c:Qh") == "checked", "x, x -> checked")
    check(S.previous_street_line("r:0:c:b33:c:Qh:c") == "aggressor", "after OOP checks the turn, IP (the flop bettor) is the aggressor")
    check(S.previous_street_line("r:0") is None, "first street: no line")
    check(S.previous_street_bets("r:0:c:b33:b80:b200:c:Qh") == 3, "a 3-bet flop has 3 bets")
    prof = {"default": "100", "rules": [
        {"line": "caller", "bets": 3, "size": "33"}, {"line": "caller", "when": "board_pairs", "size": "33"},
        {"line": "caller", "size": "x"}, {"line": "checked", "when": "card", "ranks": "7", "size": "50"}]}
    cases = [("r:0:c:b131:b459:b1279:c:9h", "9h", "33"), ("r:0:c:b131:c:9h", "9h", "x"),
             ("r:0:c:b131:c:2d", "2d", "33"), ("r:0:c:b131:b459:c:9h", "9h", "100"),
             ("r:0:c:c:7h", "7h", "50"), ("r:0:c:c:9h", "9h", "100")]
    for nid, card, want in cases:
        got = S.protocol_size(prof, b + [card], nid)
        check(got == want, f"{nid}: {want} ({got})")


def test_textures():
    print("[flop textures and profile picks]")
    t = B.texture("Ks7d2c")
    check(t["suits"] == "rainbow" and not t["paired"] and t["high"] == "K" and t["gutters"] == 0 and not t["connected"],
          f"K72 rainbow: dry, K-high ({t})")
    t = B.texture("8s7s6s")
    check(t["suits"] == "monotone" and t["connected"] and t["gutters"] == 3, f"876 monotone: 3 straights ({t})")
    check(B.texture("QdQc3h")["paired"] and not B.texture("QdQc3h")["trips"], "QQ3 is paired, not trips")
    check(B.texture("5h4d3c")["gutters"] == 3 and B.texture("As2d3c")["connected"], "wheel windows count")
    check(B.texture_matches({"high_min": "T", "not": {"paired": True}}, B.texture("Ks7d2c")), "high_min and not")
    check(not B.texture_matches({"low_max": "9"}, B.texture("Ks7d2c")), "low_max: a K is not low")
    dry = {"high": "A", "suits": "rainbow", "paired": False, "broadways": 1, "connected": False, "low_gap_min": 4}
    check(all(B.texture_matches(dry, B.texture(f)) for f in ("As9d3c", "As7d2c", "As8d3c")) and
          not any(B.texture_matches(dry, B.texture(f)) for f in ("As6d4c", "As7d6c", "As8d7c")),
          "low_gap_min 4: A93 / A72 / A83 in, A64 / A76 / A87 out")
    check(B.texture_matches({"low_gap_max": 2}, B.texture("As6d4c")), "low_gap_max: A64 is 2 apart")
    either = [{"high": "K"}, {"high": "Q", "suits": "rainbow"}]
    check(B.texture_matches(either, B.texture("Ks7s2c")), "OR: K-high two-tone matches the K branch")
    check(B.texture_matches(either, B.texture("Qs7d2c")) and not B.texture_matches(either, B.texture("Qs7s2c")),
          "OR: Q-high only with rainbow")
    check(B.texture_matches({"broadways": 2, "suits": "two_tone"}, B.texture("KsQs4d")) and
          not B.texture_matches({"broadways": 2, "suits": "two_tone"}, B.texture("KsQd4c")), "double broadway AND two-tone")
    check(B.texture_matches({"any": [{"paired": True}, {"suits": "monotone"}], "high_max": "9"}, B.texture("9s9d4c")),
          "nested any inside an AND")
    db = {"sides": ["IP", "OOP"],
          "textures": [{"when": {"suits": "monotone"}, "profiles": {"IP": "mono"}},
                       {"when": {"paired": True}, "profiles": {"IP": "paired", "OOP": "paired oop"}}],
          "default_profiles": {"IP": "std", "OOP": "std oop"}}
    check(B.pick_profiles(db, "8s7s6s") == {"IP": "mono", "OOP": "std oop"}, "a side a rule leaves out falls through")
    check(B.pick_profiles(db, "QdQc3h") == {"IP": "paired", "OOP": "paired oop"}, "paired rule")
    check(B.pick_profiles(db, "Ks7d2c") == {"IP": "std", "OOP": "std oop"}, "defaults")
    try:
        B.check_profile({"streets": {"turn": {"mode": "protocol", "profile_data": {"default": "50",
                         "rules": [{"when": "nonsense", "size": "33"}]}}}}, "x")
        check(False, "an unknown rule kind is rejected")
    except ValueError:
        check(True, "an unknown rule kind is rejected")


def test_batch(exe):
    print("[simplify_batch run: one river board]")
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "profiles"))
        with open(os.path.join(td, "spot.txt"), "w") as fh:
            fh.write("set_range OOP AA,KK,QQ,JJ,TT,99,AK,AQ,KQ\nset_range IP AA,KK,QQ,JJ,TT,AK,AQ,AJ,KQ\n"
                     "set_pot 0 0 100\nset_eff_stack 300\n#Pot#100\n#EffectiveStacks#300\n#AllinThreshold#67\n"
                     "#RiverConfig.BetSize#50\n#RiverConfigIP.BetSize#33, 75\n#RiverConfig.RaiseSize#75\n"
                     "#RiverConfigIP.RaiseSize#75\n#RiverConfig.RaiseCap#2\n#RiverConfigIP.RaiseCap#2\n")
        with open(os.path.join(td, "profiles", "a.json"), "w") as fh:
            json.dump({"name": "ip schemes", "streets": {"river": {"mode": "schemes", "schemes": ["33", "75"]}}}, fh)
        db = {"spot": "spot.txt", "flops": ["Ks7d2c"], "sides": ["IP"], "full": True,
              "textures": [{"when": {"suits": "monotone"}, "profiles": {"IP": "full"}}],
              "default_profiles": {"IP": "ip schemes"}, "out": "res",
              "settings": {"accuracy": 1.0, "search_accuracy": 2.0, "threads": 2, "save": False}}
        with open(os.path.join(td, "db.json"), "w") as fh:
            json.dump(db, fh)
        # a river-only tree keeps the test fast: deal a turn and river after the flop
        orig = B.spot_for
        B.spot_for = lambda text, flop: orig(text, flop + "8h4s")
        try:
            rc = B.main(["run", os.path.join(td, "db.json"), "--solver", exe])
        finally:
            B.spot_for = orig
        check(rc == 0, "run returns 0")
        res = json.load(open(os.path.join(td, "res", "Ks7d2c", "IP.json")))
        check(res["profile"] == "ip schemes" and list(res["choices"].get("river", {}).values())[0] in ("33", "75"),
              f"IP solved with its profile ({res['choices']})")
        summary = open(os.path.join(td, "res", "summary.csv")).read()
        check("Ks7d2c" in summary and "IP cost" in summary, "summary.csv has the flop and the cost column")


if __name__ == "__main__":
    exe = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "solver")
    test_rules()
    test_textures()
    test_batch(os.path.abspath(exe))
    if FAILS:
        print(f"{len(FAILS)} FAILED")
        sys.exit(1)
    print("ALL PASSED")
