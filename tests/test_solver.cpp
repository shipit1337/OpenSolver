// Engine smoke test: exploitability must fall toward 0 on river / turn / flop trees.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <limits>
#include <map>
#include <string>

#include "../src/cards.hpp"
#include "../src/fp16_sums.hpp"
#include "../src/game.hpp"
#include "../src/parallel.hpp"
#include "../src/range.hpp"
#include "../src/reach_digits.hpp"
#include "../src/solver.hpp"
#include "../src/state_transfer.hpp"
#include "../src/gpu.hpp"
#include "../src/upi.hpp"

using namespace pio;

template <class V>
static bool same_bytes(const V& a, const V& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

static bool bfloat_regret_reports() {
  if (fp16_sum_word(-0.f) != 0x8000u ||
      std::bit_cast<uint32_t>(fp16_sum_value(0x8000u)) != std::bit_cast<uint32_t>(-0.f)) return false;
  GameConfig cfg;
  std::string error;
  parse_cards("Ah3cQd", cfg.board);
  if (!parse_range("KK,JJ,87s,AKs", cfg.range[0], error) || !parse_range("QQ,TT,AQs,KQs", cfg.range[1], error))
    return false;
  cfg.collapse_checkdowns = true;
  cfg.pot[2] = 100;
  cfg.eff_stack = 300;
  cfg.lines.add = {{0, 25, 100}, {0, 45, 120}, {0, 65, 160}, {0, 90, 200}, {0, 0, 0, 0, 30}};
  GameTree game;
  if (!game.build(cfg, error)) return false;
  Solver solver(game);
  solver.parallel = false;
  solver.flop_ip_first = true;
  solver.avg_delay = 32;
  solver.set_flop_opening(FlopOpening::SquareRoot);
  const auto actual_storage = game.storage_floats;
  game.storage_floats = (uint64_t{1} << 30) / sizeof(float);
  solver.prepare_sampled_averaging();
  game.storage_floats = actual_storage;
  solver.select_sampled_averaging(std::nextafter(.3, 1.), true);
  if (solver.uses_bfloat_regrets(8) || !solver.uses_bfloat_regrets(9) ||
      !solver.uses_fp16_sums(1) || !solver.uses_fp16_sums(8) || !solver.uses_fp16_sums(9) ||
      !solver.uses_fp16_sums(1024) || solver.uses_fp16_sums(1025)) return false;
  auto retained = solver.strategy_average_step(99);
  if (solver.strategy_average_step(97).weight <= 3.f || solver.strategy_average_step(98).weight != 0.f ||
      retained.weight != float(1. + std::pow(99. / 100., 4.)) ||
      retained.discount != float(std::pow(98. / 100., 4.)) ||
      solver.strategy_average_step(192).weight != 0.f || solver.strategy_average_step(193).weight <= 1.f ||
      // a solve to the default 0.3% keeps pairing (#598): 194 is skipped, 195 takes both
      solver.strategy_average_step(194).weight != 0.f || solver.strategy_average_step(195).weight <= 1.f) return false;
  game.iterations = 9;
  solver.update_flop_opening();
  std::vector<uint16_t> words(game.storage_floats);
  std::vector<uint16_t> sums(game.storage_floats);
  for (size_t i = 0; i < words.size(); ++i) {
    game.regrets[i] = (static_cast<int>(i % 43) - 21) * .5f;
    words[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(game.regrets[i]) >> 16);
    sums[i] = fp16_sum_word((i % 4 == 0) ? static_cast<float>(i % 53) / 7.f : 0.f);
    game.strat[i] = fp16_sum_value(sums[i]);
  }
  const auto expected = solver.root_stats();
  std::fill(game.regrets.begin(), game.regrets.end(), 17.f);
  const auto stale = solver.root_stats();
  const auto reported = solver.root_stats_from_packed(words.data());
  if (std::memcmp(&expected, &reported, sizeof(expected)) || !std::memcmp(&stale, &reported, sizeof(stale))) return false;

  std::fill(game.strat.begin(), game.strat.end(), 1.f);
  const auto stale_sums = solver.root_stats_from_packed(words.data());
  const auto paired = solver.root_stats_from_packed(words.data(), sums.data());
  if (std::memcmp(&expected, &paired, sizeof(expected)) || !std::memcmp(&stale_sums, &paired, sizeof(paired))) return false;

  parse_cards("Ah3hQh", cfg.board);
  GameTree symmetric;
  if (!symmetric.build(cfg, error) || symmetric.perm_all.size() <= 1) return false;
  Solver restored(symmetric);
  restored.flop_ip_first = true;
  restored.avg_delay = 32;
  restored.set_flop_opening(FlopOpening::SquareRoot);
  restored.set_average_sampling(AverageSampling::Bounded);
  restored.set_bfloat_regrets(true);
  return !restored.uses_bfloat_regrets(9);
}

static bool equity_prior_startup() {
  GameConfig cfg;
  std::string error;
  parse_cards("Ah3cQd", cfg.board);
  if (!parse_range("KK,JJ,87s,AKs", cfg.range[0], error) || !parse_range("QQ,TT,AQs,KQs", cfg.range[1], error))
    return false;
  cfg.collapse_checkdowns = true;
  cfg.river_sizing = RiverSizing::Smart;
  cfg.pot[2] = 100;
  cfg.eff_stack = 1950;
  cfg.lines.add = {{0, 30, 90}, {0, 0, 30}, {0, 0, 0, 35, 110},
                   {0, 0, 0, 0, 10}, {0, 0, 0, 0, 30}, {0, 0, 0, 0, 65}, {0, 0, 0, 0, 0, 50, 120}};
  GameTree cpu_game, gpu_game;
  if (!cpu_game.build(cfg, error) || !gpu_game.build(cfg, error)) return false;
  Solver cpu(cpu_game), gpu(gpu_game);
  auto elect = [](Solver& s) {
    s.avg_delay = 32;
    s.flop_ip_first = true;
    s.pruning = false;
    s.set_flop_opening(FlopOpening::SquareRoot);
    s.set_average_sampling(AverageSampling::Bounded);
    s.set_bfloat_regrets(true);
    s.set_fp16_sums(true);
    s.late_pairs_ = true;
    s.prepare_equity_prior();
  };
  {
    GameConfig shallow = cfg;
    shallow.eff_stack = 400;
    GameTree game;
    if (!game.build(shallow, error)) return false;
    Solver short_stack(game);
    elect(short_stack);
    short_stack.apply_equity_prior(true);
    if (std::any_of(game.regrets.begin(), game.regrets.end(), [](float r) { return r != 0; })) return false;
  }
  // #634: float32 regrets (the CPU, Apple's hybrid) take the prior at 0.3% of pot, chosen as the solve's
  // target is, and not at 1%
  for (const double target : {0.003, 0.01}) {
    GameTree game;
    if (!game.build(cfg, error)) return false;
    Solver s(game);
    elect(s);
    s.set_bfloat_regrets(false);
    s.set_average_sampling(AverageSampling::AwaitingFirstGo);
    s.select_sampled_averaging(target * cfg.start_pot());
    if (s.bfloat_regrets() || !s.uses_sampled_averaging()) return false;
    s.apply_equity_prior(true);
    const bool seeded = std::any_of(game.regrets.begin(), game.regrets.end(), [](float r) { return r != 0; });
    if (seeded != (target == 0.003)) return false;
  }
  elect(cpu);
  cpu_game.regrets.back() = 7.f;
  cpu.apply_equity_prior(false);
  cpu.apply_equity_prior(true);
  if (cpu_game.regrets.back() != 7 ||
      std::any_of(cpu_game.regrets.begin(), cpu_game.regrets.end() - 1, [](float x) { return x != 0; })) return false;
  elect(cpu);
  cpu.cancel_flop_opening();
  cpu.apply_equity_prior(true);
  if (cpu_game.regrets.back() != 7) return false;
  cpu_game.regrets.back() = 0.f;
  const auto cold = cpu.root_stats();
  elect(cpu);
  cpu.apply_equity_prior(true);
  const auto seeded = cpu.root_stats();
  if (!(seeded.exploitability < cold.exploitability)) return false;
  const uint64_t river = board_mask(cfg.board) | card_bit(parse_card("9s")) | card_bit(parse_card("8c"));
  const int blocked = cpu_game.local[0][parse_combo("8c7c")];
  const int bottom = cpu_game.local[0][parse_combo("8h7h")];
  const int kings = cpu_game.local[0][parse_combo("KsKh")];
  bool distinct_ranks = false, saw_reversed_runout = false;
  std::map<uint32_t, const float*> first_on_river;
  for (const auto& node : cpu_game.nodes) {
    if (node.kind != ANodeKind::Decision || node.board_len != 5 || node.player != 0 ||
        node.num_children == 1 || cpu_game.dec_board[node.aux] != river) continue;
    const float* regrets = cpu_game.regrets.data() + node.storage;
    auto [first, inserted] = first_on_river.try_emplace(node.anode, regrets);
    if (!inserted) {
      if (std::memcmp(first->second, regrets, cpu_game.node_size(node) * sizeof(float))) return false;
      saw_reversed_runout = true;
    }
    for (int a = 0; a < node.num_children; ++a) {
      const float* row = cpu_game.regrets.data() + node.storage + a * cpu_game.num_hands(0);
      if (row[blocked] != row[bottom]) return false;
      distinct_ranks |= row[kings] != row[bottom];
    }
  }
  if (!distinct_ranks || !saw_reversed_runout) return false;
  elect(gpu);
  auto device = metal_available() ? make_metal_solve(gpu_game, UINT64_MAX) : nullptr;
  gpu.apply_equity_prior(true);
  if (!same_bytes(cpu_game.regrets, gpu_game.regrets) || !same_bytes(cpu_game.strat, gpu_game.strat)) return false;
  for (int t = 1; t <= 33; ++t) {
    cpu.iterate(t, cpu.whole_tree_first_player());
    ++cpu_game.iterations;
    cpu.update_flop_opening();
    if (device) {
      device->iterate(gpu_game, gpu, t, t == 1);
      ++gpu_game.iterations;
      gpu.update_flop_opening();
      if (t == 1 || t == 8 || t == 9 || t == 33) {
        if (t == 33) device->finish_for_cpu(gpu_game);
        else device->publish_for_cpu(gpu_game);
        const auto c = cpu.root_stats(), m = gpu.root_stats();
        if (std::abs(m.exploitability - c.exploitability) > .003 * cfg.start_pot()) return false;
      }
    }
  }
  return cpu.root_stats().exploitability < seeded.exploitability;
}

static bool sampled_averaging_election() {
  GameTree game;
  game.cfg.river_sizing = RiverSizing::Smart;
  game.cfg.pot[2] = 500;
  Solver solver(game);
  solver.flop_ip_first = true;
  solver.avg_delay = 32;
  solver.set_flop_opening(FlopOpening::SquareRoot);
  game.storage_floats = (uint64_t{1} << 30) / sizeof(float) - 1;
  solver.prepare_sampled_averaging();
  solver.select_sampled_averaging(1.5);
  if (solver.uses_sampled_averaging()) return false;
  ++game.storage_floats;
  solver.prepare_sampled_averaging();
  solver.select_sampled_averaging(5.01);  // looser than 1% of pot (#612): dense, and the choice stands
  solver.select_sampled_averaging(1.5);
  if (solver.uses_sampled_averaging()) return false;
  solver.restart_flop_opening();
  solver.select_sampled_averaging(1.5);
  if (!solver.uses_sampled_averaging()) return false;
  game.nodes.emplace_back().flags = GF_LOCKED;
  solver.restart_flop_opening();
  solver.select_sampled_averaging(1.5);
  if (solver.uses_sampled_averaging()) return false;
  game.nodes.clear();
  solver.params.gamma = 2;
  solver.prepare_sampled_averaging();
  solver.select_sampled_averaging(1.5);
  return !solver.uses_sampled_averaging();
}

// A sampled solve to a target tighter than 0.2% of pot pairs its late iterations until a report is at 0.2%, then
// sums every iteration; a report in the middle of a pair ends them once the pair is in.
static bool late_pairs_end() {
  auto solver_at = [](GameTree& game) {
    game.cfg.river_sizing = RiverSizing::Smart;
    game.cfg.pot[2] = 500;
    game.storage_floats = (uint64_t{1} << 30) / sizeof(float);
    auto solver = std::make_unique<Solver>(game);
    solver->flop_ip_first = true;
    solver->avg_delay = 32;
    solver->set_flop_opening(FlopOpening::SquareRoot);
    solver->prepare_sampled_averaging();
    solver->select_sampled_averaging(0.5);  // 0.1% of pot
    return solver;
  };
  GameTree game, other;
  auto solver = solver_at(game), now = solver_at(other);
  if (!solver->uses_sampled_averaging() || !solver->late_pairs_) return false;
  int skipped = 0, paired = 0;
  for (int t = 200; t < 210; ++t) (solver->strategy_average_step(t).weight == 0.f ? skipped : paired) = t;
  if (!skipped || !paired) return false;
  solver->late_pairs_reported(1.01, paired);  // above 0.2% of pot
  solver->late_pairs_iterated();
  if (!solver->late_pairs_) return false;
  solver->late_pairs_reported(1.0, skipped);  // there, mid pair: after the next iteration
  if (!solver->late_pairs_) return false;
  solver->late_pairs_iterated();
  if (solver->late_pairs_ || solver->strategy_average_step(skipped + 2).weight != 1.f) return false;
  now->late_pairs_reported(0.8, paired);  // at a pair's end: at once
  return !now->late_pairs_ && now->strategy_average_step(paired + 1).weight == 1.f;
}

static bool low_reach_average_strategy() {
  GameConfig cfg;
  parse_cards("Kh9d4h2c3s", cfg.board);
  cfg.pot[2] = 60;
  cfg.eff_stack = 100;
  cfg.lines.add = {{10, 30, 70}, {30}, {60}};
  cfg.range[0].fill(1.f);
  cfg.range[1].fill(1.f);
  std::string err;
  GameTree game;
  if (!game.build(cfg, err)) return false;
  Solver solver(game);
  std::array<bool, 5> tested{};
  for (unsigned i = 0; i < game.nodes.size(); ++i) {
    const auto& node = game.nodes[i];
    if (node.kind != ANodeKind::Decision) continue;
    const int actions = node.num_children, hands = game.num_hands(node.player);
    if (actions < 1 || actions > 4) return false;
    tested[actions] = true;
    float* sums = game.strat.data() + node.storage;
    for (int a = 0; a < actions; ++a) {
      for (int h = 0; h < hands; ++h) {
        int j = a * hands + h;
        sums[j] = h % 4 == 0 ? float(a + 1) : 0.f;
        game.regrets[node.storage + j] = h % 3 == 0 ? -1.f : float(a + 1) * .37f;
      }
    }
    sums[3] = 10000.f;
    sums[1] = 1.f;
    sums[2] = std::nextafter(1.f, 2.f);
    std::vector<float> expected(actions * hands), actual(actions * hands);
    solver.current_strategy(i, expected.data());
    for (int h = 0; h < hands; ++h) {
      float total = 0;
      for (int a = 0; a < actions; ++a) total += sums[a * hands + h];
      if (total > 1.f)
        for (int a = 0; a < actions; ++a) expected[a * hands + h] = sums[a * hands + h] / total;
    }
    solver.average_strategy(i, actual.data());
    if (!same_bytes(expected, actual)) {
      std::printf("Low-reach average strategy differs at node %u with %d actions\n", i, actions);
      return false;
    }
  }
  return std::all_of(tested.begin() + 1, tested.end(), [](bool ran) { return ran; });
}

static bool parallel_equivalence() {
  const int saved_threads = pool().threads();
  for (bool compressed : {false, true}) {
    for (bool iso : {false, true}) {
      GameConfig cfg;
      parse_cards("Kh9h4h", cfg.board);
      std::string err;
      RangeWeights weights;
      if (!parse_range("AA,KK,QQ,AKs,AQo", weights, err)) return false;
      cfg.range[0] = weights;
      if (!parse_range("AA,KK,JJ,AQs,KQo", weights, err)) return false;
      cfg.range[1] = weights;
      cfg.pot[2] = 60;
      // Keep bets below all-in: early all-in kernels intentionally partition
      // runout sums by thread count, which can change float rounding even with
      // the original scheduler. Ordinary chance reductions have a fixed order.
      cfg.eff_stack = 1000;
      cfg.iso_flop = iso;
      cfg.lines.add = {{20, 20, 60, 60, 200}, {0, 20, 20, 60, 60}, {20, 200}};
      GameTree g;
      g.compressed = compressed;
      if (!g.build(cfg, err)) return false;
      Solver s(g);
      pool().set_threads(1);
      for (int t = 1; t <= 10; ++t) s.iterate(t);
      const auto regrets = g.regrets, strat = g.strat;
      const auto regrets_q = g.regrets_q;
      const auto strat_q = g.strat_q;
      const auto rscale = g.rscale, sscale = g.sscale;
      const RootStats expected = s.root_stats();
      for (int threads : {2, 8}) {
        g.clear_storage();
        pool().set_threads(threads);
        for (int t = 1; t <= 10; ++t) s.iterate(t);
        const RootStats actual = s.root_stats();
        if (!same_bytes(regrets, g.regrets) || !same_bytes(strat, g.strat) ||
            !same_bytes(regrets_q, g.regrets_q) || !same_bytes(strat_q, g.strat_q) ||
            !same_bytes(rscale, g.rscale) || !same_bytes(sscale, g.sscale) ||
            actual.ev[0] != expected.ev[0] || actual.ev[1] != expected.ev[1] ||
            actual.mes[0] != expected.mes[0] || actual.mes[1] != expected.mes[1] ||
            actual.exploitability != expected.exploitability) {
          std::printf("Parallel result differs: threads=%d compressed=%d iso=%d\n", threads, compressed, iso);
          pool().set_threads(saved_threads);
          return false;
        }
      }
    }
  }
  pool().set_threads(saved_threads);
  std::printf("[parallel equivalence] strategies, regrets, scales and stats byte-identical\n");
  return true;
}

static bool run(const char* name, const char* board, const char* r0, const char* r1, int pot, int stack,
                std::vector<std::vector<int32_t>> lines, int iters, double target_frac, bool iso = true) {
  GameConfig cfg;
  parse_cards(board, cfg.board);
  std::string err;
  RangeWeights w;
  if (!parse_range(r0, w, err)) { std::printf("range0: %s\n", err.c_str()); return false; }
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = w[i];
  if (!parse_range(r1, w, err)) { std::printf("range1: %s\n", err.c_str()); return false; }
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[1][i] = w[i];
  cfg.pot[2] = pot;
  cfg.eff_stack = stack;
  cfg.lines.add = lines;
  cfg.iso_flop = iso;
  GameTree g;
  auto t0 = std::chrono::steady_clock::now();
  if (!g.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
  double tb = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[%s] nodes=%zu chances=%zu showdown boards=%zu storage=%.1f MB hands=%d/%d build=%.2fs\n", name,
              g.nodes.size(), g.chances.size(), g.showdowns.size(), g.storage_floats * 8.0 / 1e6, g.num_hands(0),
              g.num_hands(1), tb);
  Solver s(g);
  auto t1 = std::chrono::steady_clock::now();
  RootStats st{};
  for (int t = 1; t <= iters; ++t) {
    s.iterate(t);
    if (t % (iters / 5 > 0 ? iters / 5 : 1) == 0 || t == iters) {
      st = s.root_stats();
      double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
      std::printf("  iter %4d  EV OOP %.4f  EV IP %.4f  MES %.4f/%.4f  explo %.5f (%.4f%% pot)  %.2fs\n", t, st.ev[0],
                  st.ev[1], st.mes[0], st.mes[1], st.exploitability, 100 * st.exploitability / pot, el);
    }
  }
  bool ok = st.exploitability < target_frac * pot && std::abs(st.ev[0] + st.ev[1] - pot) < 1e-3 * pot;
  std::printf("  %s\n", ok ? "OK" : "NOT CONVERGED / EV SUM WRONG");
  return ok;
}

// Regret-based pruning (#51): two identical pruned runs must agree bit-for-bit (no parallelism
// nondeterminism via the prune decision), the EVs must still sum to the pot, and the pruned run
// must reach about the unpruned exploitability in the same number of iterations. The revisit
// schedule is exercised by using a small prune_period.
// Pruning below the flop: hands that share a card with a node's board (the dealt turn / river) never
// occur there, so they must not keep an action alive (they play every action uniformly on zero regrets).
// Checked on a river node directly, then a flop tree solved with pruning must stay deterministic and
// converge like the unpruned solve.
static bool pruning_ignores_blocked_hands() {
  GameConfig cfg;
  parse_cards("Kh9d4h", cfg.board);
  std::string err;
  RangeWeights w;
  if (!parse_range("AA,KK,QQ,JJ,TT,99,AK,AQ,AJ,KQ,KJ,QJ,JT,T9,A5s,65s", w, err)) return false;
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = w[i];
  if (!parse_range("AA,KK,QQ,JJ,TT,99,88,AK,AQ:0.5,KQ,QJ,JT,98s,76s", w, err)) return false;
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[1][i] = w[i];
  cfg.pot[2] = 60;
  cfg.eff_stack = 200;
  cfg.lines.add = {{20, 20, 60, 60, 200}, {0, 20, 20, 60, 60}, {0, 0, 40}, {20, 200}, {0, 0, 0, 0, 30, 30}, {0, 0, 0, 0, 30, 90}};
  GameTree g;
  if (!g.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
  // a river decision node of OOP where some of OOP's hands are blocked by the turn / river
  Solver s0(g);
  const int H = g.num_hands(0);
  uint32_t ni = UINT32_MAX;
  int blocked = -1, live = -1;
  for (uint32_t i = 0; i < g.nodes.size() && ni == UINT32_MAX; ++i) {
    const GNode& n = g.nodes[i];
    if (n.kind != ANodeKind::Decision || n.board_len != 5 || n.player != 0) continue;
    blocked = live = -1;
    for (int h = 0; h < H; ++h) {
      if (combo_mask(g.hands[0][h]) & g.dec_board[n.aux]) blocked = h;
      else live = h;
    }
    if (blocked >= 0 && live >= 0) ni = i;
  }
  if (ni == UINT32_MAX) { std::printf("[pruning, blocked hands] no river node with blocked hands\n"); return false; }
  std::vector<float> row(H, 0.0f);
  row[blocked] = 0.5f;
  const bool skip_blocked = s0.prunable_row(ni, 0, row.data());
  row[live] = 0.25f;
  const bool keep_live = !s0.prunable_row(ni, 0, row.data());
  // the solve: pruning (twice, for determinism) against no pruning
  GameTree g1, g2, g3;
  if (!g1.build(cfg, err) || !g2.build(cfg, err) || !g3.build(cfg, err)) { std::printf("[pruning, blocked hands] build\n"); return false; }
  Solver a(g1), b(g2), off(g3);
  off.pruning = false;
  for (int t = 1; t <= 200; ++t) {
    a.iterate(t);
    b.iterate(t);
    off.iterate(t);
  }
  const RootStats ra = a.root_stats(), rb = b.root_stats(), ro = off.root_stats();
  const bool det = ra.ev[0] == rb.ev[0] && ra.exploitability == rb.exploitability && g1.regrets == g2.regrets;
  const bool conv = ra.exploitability <= ro.exploitability * 1.5 + 0.0005 * 60;
  std::printf("[pruning, blocked hands] river row: blocked-only %s, live %s; flop tree explo on=%.5f off=%.5f %s%s\n",
              skip_blocked ? "prunable" : "KEPT", keep_live ? "kept" : "PRUNED", ra.exploitability, ro.exploitability,
              det ? "deterministic " : "NONDETERMINISTIC ", conv ? "converged" : "DIVERGED");
  return skip_blocked && keep_live && det && conv;
}

static bool run_pruning() {
  const char* board = "KhQs7d4c2s";
  const char* r0 = "AA,KK,QQ,77,44,22,AK,AQ,KQ,QJs,JTs,T9s,98s,65s,A5s";
  const char* r1 = "AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s";
  const int pot = 100;
  auto build = [&](GameTree& g) {
    GameConfig cfg;
    parse_cards(board, cfg.board);
    std::string err;
    RangeWeights w;
    if (!parse_range(r0, w, err)) return false;
    for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = w[i];
    if (!parse_range(r1, w, err)) return false;
    for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[1][i] = w[i];
    cfg.pot[2] = pot;
    cfg.eff_stack = 200;
    cfg.lines.add = {{75, 200}, {0, 75, 200}, {0, 50}, {75}};
    return g.build(cfg, err);
  };
  GameTree g_off, g_on1, g_on2;
  if (!build(g_off) || !build(g_on1) || !build(g_on2)) {
    std::printf("[pruning] build failed\n");
    return false;
  }
  Solver s_off(g_off), s_on1(g_on1), s_on2(g_on2);
  s_on1.pruning = s_on2.pruning = true;
  s_on1.prune_period = s_on2.prune_period = 7;
  const int iters = 400;
  for (int t = 1; t <= iters; ++t) {
    s_off.iterate(t);
    s_on1.iterate(t);
    s_on2.iterate(t);
  }
  RootStats off = s_off.root_stats(), on1 = s_on1.root_stats(), on2 = s_on2.root_stats();
  bool det = on1.ev[0] == on2.ev[0] && on1.ev[1] == on2.ev[1] && on1.exploitability == on2.exploitability;
  bool sum = std::abs(on1.ev[0] + on1.ev[1] - pot) < 1e-3 * pot;
  bool conv = on1.exploitability <= off.exploitability * 1.5 + 0.0005 * pot;
  std::printf("[pruning] explo off=%.5f on=%.5f  %s%s%s\n", off.exploitability, on1.exploitability,
              det ? "deterministic " : "NONDETERMINISTIC ", sum ? "ev-sum-ok " : "EV-SUM-WRONG ",
              conv ? "converged" : "DIVERGED");
  return det && sum && conv;
}

// #98: memory_bytes_for must price the set_predictive preds array (storage_floats * 4, never
// compressed) under with_preds, and follow the actual preds allocation state without it.
static bool mem_accounting() {
  GameConfig cfg;
  parse_cards("KhQs7d4c2s", cfg.board);
  std::string err;
  RangeWeights w;
  if (!parse_range("AA,KK,QQ,77,44,22,AK,AQ,KQ,QJs,JTs,T9s,98s,65s,A5s", w, err)) return false;
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = w[i];
  if (!parse_range("AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s", w, err)) return false;
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[1][i] = w[i];
  cfg.pot[2] = 100;
  cfg.eff_stack = 200;
  cfg.lines.add = {{75, 200}, {0, 75, 200}, {0, 50}, {75}};
  GameTree g;
  if (!g.build(cfg, err)) return false;
  const uint64_t preds_bytes = g.storage_floats * sizeof(float);
  bool ok = g.memory_bytes_for(false, true) - g.memory_bytes_for(false, false) == preds_bytes &&
            g.memory_bytes_for(true, true) - g.memory_bytes_for(true, false) == preds_bytes &&
            g.memory_bytes() == g.memory_bytes_for(g.compressed, false);  // preds still empty
  g.preds.resize(g.storage_floats);  // what set_predictive allocates
  ok = ok && g.memory_bytes() == g.memory_bytes_for(g.compressed, true);
  std::printf("[mem] preds accounting %s\n", ok ? "OK" : "WRONG");
  return ok;
}

// #89: the AVX-512 showdown kernel must reproduce the scalar one bit for bit. Every showdown board
// of a river, a turn and a flop tree, both perspectives, with random reaches (some exact zeros, so
// blocked and empty groups occur), random payoffs and a non-zero `out` to accumulate into.
static bool showdown_kernels_match() {
  struct Spot {
    const char *board, *r0, *r1;
  } spots[] = {
      {"KhQs7d4c2s", "AA,KK,QQ,77,44,22,AK,AQ,KQ,QJs,JTs,T9s,98s,65s,A5s", "AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s"},
      {"KhQs7d4c", "22+,A2+,K2+,Q2+,J2+,T2+,92+,82+,72+,62+,52+,42+,32", "22+,A2s+,K5s+,Q8s+,J8s+,T7s+,A8o+,KTo+"},
      {"Kh9h4h", "AA,KK,QQ,JJ,TT,99,AK,AQ,AJ,KQ,KJ,QJ,JT,T9", "AA,KK,QQ,JJ,TT,99,88,AK,AQ,KQ,QJ,JT"},
  };
  uint64_t rng = 0x9e3779b97f4a7c15ull;
  auto next = [&] {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return rng;
  };
  auto unit = [&] { return static_cast<float>(next() >> 40) / static_cast<float>(1 << 24); };
  long boards = 0, bad = 0, bad_compat = 0;
  for (const Spot& sp : spots) {
    GameConfig cfg;
    parse_cards(sp.board, cfg.board);
    std::string err;
    RangeWeights w;
    if (!parse_range(sp.r0, w, err)) return false;
    for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = w[i];
    if (!parse_range(sp.r1, w, err)) return false;
    for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[1][i] = w[i];
    cfg.pot[2] = 100;
    cfg.eff_stack = 200;
    cfg.lines.add = {{0, 50}};
    GameTree g;
    if (!g.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
    for (const ShowdownBoard& sb : g.showdowns) {
      for (int p = 0; p < 2; ++p) {
        const int Hp = g.num_hands(p), Ho = g.num_hands(1 - p);
        std::vector<float> ro(Ho), a(Hp), b;
        for (float& x : ro) x = next() % 5 == 0 ? 0.0f : unit();
        for (float& x : a) x = 100 * unit() - 50;
        b = a;
        const float W = 150 * unit(), L = -100 * unit(), T = 0.5f * (W + L);
        std::vector<float> ca(Hp, 0.0f), cb(Hp, 0.0f);
        showdown_board_scalar(sb, W, L, T, p, ro.data(), a.data(), ca.data());
#if PIO_SHOWDOWN_AVX512
        showdown_board_avx512(sb, W, L, T, p, ro.data(), b.data(), cb.data());
        bad += std::memcmp(a.data(), b.data(), sizeof(float) * Hp) != 0;
        bad += std::memcmp(ca.data(), cb.data(), sizeof(float) * Hp) != 0;
#else
        (void)b;
        (void)cb;
#endif
        // fused opponent fold (call_with_opp_fold): out_fold = plain showdown + pay * compat(fro * fsig)
        {
          std::vector<float> xf(Ho), fa(Hp, 0.0f), fb(Hp, 0.0f), plain(Hp, 0.0f);
          for (float& x : xf) x = next() % 4 == 0 ? 0.0f : unit();
          const SdFold fd{xf.data(), 80 * unit() - 20};
          showdown_board_scalar(sb, W, L, T, p, ro.data(), fa.data(), nullptr, &fd);
#if PIO_SHOWDOWN_AVX512
          showdown_board_avx512(sb, W, L, T, p, ro.data(), fb.data(), nullptr, &fd);
          bad += std::memcmp(fa.data(), fb.data(), sizeof(float) * Hp) != 0;
#endif
          showdown_board_scalar(sb, W, L, T, p, ro.data(), plain.data());
          for (const SdEntry& e : sb.ent[p]) {
            double m = 0;
            for (const SdEntry& q : sb.ent[1 - p])
              if (q.c1 != e.c1 && q.c1 != e.c2 && q.c2 != e.c1 && q.c2 != e.c2) m += xf[q.idx];
            const double want = plain[e.idx] + fd.pay * m;
            // float rounding of the two terms (they can cancel): relative to their magnitudes
            if (std::fabs(fa[e.idx] - want) > 1e-5 * (1 + std::fabs(plain[e.idx]) + std::fabs(fd.pay * m))) {
              ++bad_compat;
            }
          }
        }
        // compat must be the card-removal compatible mass (call_and_fold's fold row)
        for (const SdEntry& e : sb.ent[p]) {
          double want = 0;
          for (const SdEntry& q : sb.ent[1 - p])
            if (q.c1 != e.c1 && q.c1 != e.c2 && q.c2 != e.c1 && q.c2 != e.c2) want += ro[q.idx];
          if (std::fabs(ca[e.idx] - want) > 1e-4 * (1 + std::fabs(want))) ++bad_compat;
        }
        ++boards;
      }
    }
  }
  std::printf("[showdown] AVX-512 vs scalar kernel: %ld of %ld board/player pairs differ%s; %ld wrong compat values\n",
              bad, boards, PIO_SHOWDOWN_AVX512 ? "" : " (AVX-512 kernel not built: scalar only)", bad_compat);
  return bad == 0 && bad_compat == 0 && boards > 0;
}

// Solver::sums_above_river (the rough solve of prune_rare): the regrets everywhere and the strategy sums at the
// flop and turn are the bytes a solve keeping every sum has; the river's sums are left alone. 32- and 16-bit rows.
static bool sums_above_river() {
  GameConfig cfg;
  parse_cards("KhQs7d", cfg.board);
  std::string err;
  RangeWeights w;
  if (!parse_range("AA,KK,QQ,JJ,TT,AK,AQ,KQ,QJs,JTs", w, err)) return false;
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = cfg.range[1][i] = w[i];
  cfg.pot[2] = 100;
  cfg.eff_stack = 150;
  cfg.lines.add = {{0, 50}, {50, 150}, {0, 0, 0, 40}, {0, 0, 0, 0, 30}, {0, 0, 0, 0, 0, 30}};
  for (bool compressed : {false, true}) {
    GameTree all, above;
    if (!all.build(cfg, err) || !above.build(cfg, err)) return false;
    if (compressed) {
      all.compressed = above.compressed = true;
      all.allocate_storage();
      above.allocate_storage();
    }
    Solver s_all(all), s_above(above);
    s_above.sums_above_river = true;
    for (int t = 1; t <= 12; ++t) {
      s_all.iterate(t);
      s_above.iterate(t);
    }
    bool turn = false, river_summed = false;
    for (uint32_t ni = 0; ni < all.nodes.size(); ++ni) {
      const GNode& n = all.nodes[ni];
      if (n.kind != ANodeKind::Decision || GameTree::shares_row(n)) continue;
      const size_t size = all.node_size(n);
      std::vector<float> a(size), b(size);
      const float* ra = all.regrets_ro(n, a.data());
      const float* rb = above.regrets_ro(above.nodes[ni], b.data());
      if (std::memcmp(ra, rb, size * sizeof(float))) return false;
      const float* sa = all.strat_ro(n, a.data());
      const float* sb = above.strat_ro(above.nodes[ni], b.data());
      turn |= n.board_len == 4;
      if (n.board_len < 5) {
        if (std::memcmp(sa, sb, size * sizeof(float))) return false;
      } else {
        if (std::any_of(sb, sb + size, [](float x) { return x != 0.f; })) return false;
        river_summed |= std::any_of(sa, sa + size, [](float x) { return x != 0.f; });
      }
    }
    if (!turn || !river_summed) return false;
  }
  return true;
}

// #182: decompressing a 16-bit tree mid-solve keeps every value (same decode as regrets_ro /
// strat_ro), and the solve continues on float32 storage.
static bool decompress_midsolve() {
  GameConfig cfg;
  parse_cards("KhQs7d", cfg.board);
  std::string err;
  RangeWeights w;
  if (!parse_range("AA,KK,QQ,JJ,TT,AK,AQ,KQ,QJs,JTs", w, err)) return false;
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = cfg.range[1][i] = w[i];
  cfg.pot[2] = 100;
  cfg.eff_stack = 150;
  cfg.lines.add = {{0, 50}, {50, 150}};
  GameTree g;
  if (!g.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
  g.compressed = true;
  g.allocate_storage();
  Solver s(g);
  for (int t = 1; t <= 40; ++t) s.iterate(t);
  std::vector<float> before;
  for (uint32_t ni = 0; ni < g.nodes.size(); ++ni) {
    const GNode& n = g.nodes[ni];
    if (n.kind != ANodeKind::Decision) continue;
    std::vector<float> a(g.node_size(n)), b(g.node_size(n));
    const float* r = g.regrets_ro(n, a.data());
    const float* st = g.strat_ro(n, b.data());
    before.insert(before.end(), r, r + a.size());
    before.insert(before.end(), st, st + b.size());
  }
  const double e0 = s.root_stats().exploitability;
  g.decompress();
  std::vector<float> after;
  for (uint32_t ni = 0; ni < g.nodes.size(); ++ni) {
    const GNode& n = g.nodes[ni];
    if (n.kind != ANodeKind::Decision) continue;
    const float* r = g.regrets_ro(n, nullptr);
    const float* st = g.strat_ro(n, nullptr);
    after.insert(after.end(), r, r + g.node_size(n));
    after.insert(after.end(), st, st + g.node_size(n));
  }
  const bool same = !g.compressed && g.regrets_q.empty() && before == after;
  const double e1 = s.root_stats().exploitability;
  for (int t = 41; t <= 120; ++t) s.iterate(t);
  const double e2 = s.root_stats().exploitability;
  std::printf("[decompress] values %s, exploitability %.5f == %.5f, then %.5f after 80 more float32 iterations\n",
              same ? "identical" : "DIFFER", e0, e1, e2);
  return same && e0 == e1 && e2 < e1;
}

// #272: 16-bit strategy sums are committed with stochastic rounding. A slot that gains 0.1 of its node's
// 16-bit step per iteration (while another slot holds the node's maximum, so the scale stays put) must
// grow by about 0.1 step per iteration on average; rounded to nearest it would stay at 0 forever. The
// rounding depends only on the slot and the seed, so a replay gives the same bytes.
static bool stochastic_sums() {
  GameConfig cfg;
  parse_cards("KhQs7d", cfg.board);
  std::string err;
  RangeWeights w;
  // A wide range, so the mean is over ~1,200 slots: with 2000 draws each slot's count has a standard
  // deviation of ~13 steps, which a 12-slot node (AA,KK,QQ) only averages down to ~4.
  if (!parse_range("22+,A2s+,K2s+,Q2s+,J2s+,T2s+,92s+,82s+,72s+,62s+,52s+,42s+,32s,A2o+,K2o+,Q2o+,J2o+,T2o+,"
                   "92o+,82o+,72o+,62o+,52o+,42o+,32o", w, err))
    return false;
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = cfg.range[1][i] = w[i];
  cfg.pot[2] = 100;
  cfg.eff_stack = 150;
  cfg.lines.add = {{0, 50}};
  GameTree g;
  g.compressed = true;
  if (!g.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
  // IP's decision after the check: the root (OOP can only check) has one action and stores nothing (#567)
  const GNode& n = g.nodes[g.nodes[0].first_child];
  const size_t len = g.node_size(n);
  std::vector<float> buf(len);
  auto run = [&](int iters) {
    std::vector<float> s(len, 0.0f);
    s[0] = 65535.0f;  // the node's maximum: one step = 1.0
    g.round_seed = 0;
    g.strat_commit(n, s.data());
    for (int t = 1; t <= iters; ++t) {
      g.round_seed = static_cast<uint32_t>(t) * 0x27D4EB2Fu + 0x165667B1u;
      const float* cur = g.strat_ro(n, buf.data());
      std::vector<float> nx(cur, cur + len);
      for (size_t i = 1; i < len; ++i) nx[i] += 0.1f;
      nx[0] = 65535.0f;
      g.strat_commit(n, nx.data());
    }
    const float* cur = g.strat_ro(n, buf.data());
    return std::vector<float>(cur, cur + len);
  };
  const auto a = run(2000), b = run(2000);
  double mean = 0;
  for (size_t i = 1; i < len; ++i) mean += a[i];
  mean /= static_cast<double>(len - 1);
  // Expected 200 steps; the spread per slot is ~sqrt(2000 * 0.09) = 13, far less on the mean.
  const bool ok = a == b && len > 2 && std::fabs(mean - 200.0) < 2.0;
  std::printf("[stochastic sums] 2000 increments of 0.1 step: mean %.2f steps (expect 200, nearest rounding: 0), "
              "replay %s\n", mean, a == b ? "identical" : "DIFFERS");
  return ok;
}

// All-in terminals before the river: the outcome-table path must match evaluating every runout with
// the showdown kernel (flop all-in: 1176 runouts; turn all-in: 48), both players, random reaches.
static bool allin_tables_match() {
  struct Spot {
    const char* board;
    int stack;
    std::vector<std::vector<int>> lines;
  } spots[] = {{"KhQs7d", 150, {{0, 50}, {50, 150}}}, {"KhQs7d4c", 150, {{0, 150}}}};
  uint64_t rng = 0x243f6a8885a308d3ull;
  auto unit = [&] {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return static_cast<float>(rng >> 40) / static_cast<float>(1 << 24);
  };
  long terminals = 0, bad = 0;
  double worst = 0;
  for (const Spot& sp : spots) {
    GameConfig cfg;
    parse_cards(sp.board, cfg.board);
    std::string err;
    RangeWeights w;
    if (!parse_range("AA,KK,QQ,JJ,TT,99,77,44,AK,AQ,AJ,KQ,KJ,QJ,JT,T9s,98s,87s,A5s", w, err)) return false;
    for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = w[i];
    if (!parse_range("AA,KK,QQ,JJ,TT,88,77,AK,AQ,KQ,KT,QJ,QT,JT,J9s,T9s,65s", w, err)) return false;
    for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[1][i] = w[i];
    cfg.pot[2] = 100;
    cfg.eff_stack = sp.stack;
    cfg.lines.add = sp.lines;
    GameTree g;
    if (!g.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
    Solver s(g);
    for (const GNode& n : g.nodes) {
      if (n.kind != ANodeKind::Showdown || n.board_len == 5) continue;
      if (!g.allins[n.aux].built()) { ++bad; continue; }
      for (int p = 0; p < 2; ++p) {
        const int Hp = g.num_hands(p), Ho = g.num_hands(1 - p);
        std::vector<float> ro(Ho), a(Hp), b(Hp);
        for (float& x : ro) x = unit() < 0.3f ? 0.0f : unit();
        s.allin_tables = true;
        s.showdown_value(n, p, ro.data(), a.data());
        s.allin_tables = false;
        s.showdown_value(n, p, ro.data(), b.data());
        double mag = 0;
        for (int h = 0; h < Hp; ++h) mag = std::max(mag, std::fabs(static_cast<double>(b[h])));
        for (int h = 0; h < Hp; ++h) {
          const double d = std::fabs(static_cast<double>(a[h]) - b[h]) / (1.0 + mag);
          worst = std::max(worst, d);
          if (d > 2e-5) ++bad;
        }
        ++terminals;
      }
    }
  }
  std::printf("[allin tables] %ld terminal/player pairs, worst relative difference %.2e, %ld bad\n", terminals, worst, bad);
  return bad == 0 && terminals > 0;
}

static bool gpu_postflop_allin_table_matches() {
  if (!gpu_available()) return true;
  GameConfig cfg;
  parse_cards("KhQs7d", cfg.board);
  std::string err;
  if (!parse_range("22+,A2s+,K5s+,Q8s+,J8s+,T7s+,97s+,86s+,76s,65s,A8o+,KTo+,QTo+,JTo", cfg.range[0], err))
    return false;
  cfg.range[1].fill(1);
  cfg.range[1][0] = 0;
  cfg.pot[2] = 100;
  cfg.eff_stack = 150;
  cfg.lines.add = {{150}};
  cfg.lines.force = {{150, 150}};
  GameTree tree;
  if (!tree.build(cfg, err) || tree.allins.size() != 1) return false;
  auto& counts = tree.allins.front().e2;
  auto expected = std::move(counts);
  counts.clear();
  tree.gpu_tables = true;
  tree.build_allin_tables();
  std::printf("[GPU postflop flop all-in] %zu hand pairs, counts %s\n", expected.size(),
              counts == expected ? "identical" : "differ");
  return !expected.empty() && counts == expected;
}

// #505: the deal of the flops. On all 1,755 flops at their class sizes two hands that share no card are
// dealt C(48,3) = 17,296 of the 22,100 flops, whoever holds them, and what the two players get adds up
// to the dead money: nobody else is at the table. The weights of the flops' 42,120 suit variants were
// summed as floats and came out 3.5e-4 over (as for 17,302 flops), which took that share of the dead
// money out of every flop; the values of the variants were summed as floats too, which moved one flop
// exit by another 9e-5 of it.
static bool flop_deal_adds_up() {
  // the flops by suit class: the smallest of a flop's 24 suit variants stands for all of them
  std::map<std::array<int, 3>, int> classes;
  for (int a = 0; a < NUM_CARDS; ++a)
    for (int b = a + 1; b < NUM_CARDS; ++b)
      for (int c = b + 1; c < NUM_CARDS; ++c) {
        std::array<int, 3> least{NUM_CARDS, 0, 0};
        for (int pm = 0; pm < NUM_SUIT_PERMS; ++pm) {
          std::array<int, 3> v{PERM_CARD[pm][a], PERM_CARD[pm][b], PERM_CARD[pm][c]};
          std::sort(v.begin(), v.end());
          least = std::min(least, v);
        }
        ++classes[least];
      }
  const int dead = 1000, stack = 800;
  const char* spots[2][2] = {{"QQ,T9s,32o", "AA,KQs,72o"}, {"KK", "AA"}};
  bool all = classes.size() == 1755;
  for (auto& ranges : spots) {
    GameConfig cfg;
    cfg.preflop = true;
    cfg.collapse_checkdowns = true;
    std::string err;
    for (int p = 0; p < 2; ++p) {
      RangeWeights w;
      if (!parse_range(ranges[p], w, err)) return false;
      for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[p][i] = w[i];
    }
    cfg.pot[0] = 100, cfg.pot[1] = 50, cfg.pot[2] = dead;
    cfg.eff_stack = stack;
    cfg.lines.add = {{250, 250}, {250, 800, 800}, {100, 350, 350}, {100, 350, 800, 800}, {100, 100}};
    int exits = 0;
    {  // every exit short of all-in goes to the flops, to be checked down there
      GameTree pf;
      if (!pf.build(cfg, err, false)) { std::printf("preflop build: %s\n", err.c_str()); return false; }
      for (const ActionNode* an : pf.anodes) {
        if (!an->preflop_exit || an->line.back() >= stack) continue;
        Schematic sc;
        sc.exit_line = an->line;
        sc.pot[0] = sc.pot[1] = an->line.back();
        sc.pot[2] = dead;
        sc.eff_stack = stack - an->line.back();
        cfg.schematics.push_back(sc);
        ++exits;
      }
    }
    for (auto& [cards, count] : classes) cfg.subset.push_back({static_cast<float>(count), {cards[0], cards[1], cards[2]}});
    // with set_zero_sum_subset off and on (#513): on all flops the two are one game
    double values[2][2];
    for (int one_weight = 0; one_weight < 2; ++one_weight) {
    cfg.zero_sum_subset = one_weight != 0;
    GameTree g;
    if (!g.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
    // the tables of the deal: every pair of hands is dealt 17,296 flops of 22,100
    const double want = 17296.0 / 22100.0;
    double worst = 0, one = 0;
    const bool scaled = g.flop_scale[0].size() == static_cast<size_t>(g.num_hands(0)) &&
                        g.flop_scale[1].size() == static_cast<size_t>(g.num_hands(1));
    const bool unscaled = g.flop_scale[0].empty() && g.flop_scale[1].empty();
    for (int p = 0; p < 2; ++p)
      for (int h = 0; h < g.num_hands(p); ++h)
        for (int j = 0; j < g.num_hands(1 - p); ++j) {
          if (combo_mask(g.hands[p][h]) & combo_mask(g.hands[1 - p][j])) continue;
          const double n = g.flop_compat[p][g.flop_index(p, h, j)];
          worst = std::max(worst, std::abs(n / want - 1));
          if (scaled) one = std::max(one, std::abs(n * g.flop_scale[p][h] * g.flop_scale[1 - p][j] - 1));  // no pair is scaled
        }
    // The values before any solving, every action as likely as the next. A float holds the four terms
    // of a pair's count to 6e-8 each and a value of 1,000 to 6e-5; main was out by 3.5e-4 and by 0.1.
    Solver s(g);
    const RootStats st = s.root_stats();
    const double off = st.ev[0] + st.ev[1] - dead;
    values[one_weight][0] = st.ev[0], values[one_weight][1] = st.ev[1];
    const double moved = std::max(std::abs(values[one_weight][0] - values[0][0]), std::abs(values[one_weight][1] - values[0][1]));
    const bool ok = exits == 3 && worst < 1e-6 && one < 1e-6 && (one_weight ? scaled : unscaled) && std::abs(off) < 2e-3 && moved < 2e-3;
    std::printf("[flop deal] %s v %s, %zu flops, %d exits to them, set_zero_sum_subset %s: a pair of hands is dealt 17,296 of "
                "22,100 flops to %.1e of that%s, and the two values (%.4f, %.4f) add up to the dead %d to %+.5f%s  %s\n",
                ranges[0], ranges[1], classes.size(), exits, one_weight ? "on" : "off", worst,
                one_weight ? (", at a weight of 1 to " + std::to_string(one)).c_str() : "", st.ev[0], st.ev[1], dead, off,
                one_weight ? (", the values of the switch off to " + std::to_string(moved)).c_str() : "", ok ? "OK" : "FAILED");
    all = all && ok;
    }
  }
  return all;
}

// #748: compare the packed weights with the actual legal flops, and both
// sums with a scalar walk in opponent order. Include zero reaches, blocked
// pairs and the last partial block of each player's range.
static bool check_flop_weights(const GameTree& g) {
  double weight = 0;
  for (const auto& f : g.cfg.subset) weight += f.weight;
  const int width = GameTree::kFlopBlock;
  for (int p = 0; p < 2; ++p) {
    const int o = 1 - p;
    std::vector<float> reach(g.num_hands(o));
    for (int j = 0; j < g.num_hands(o); ++j) reach[j] = (j * 13 % 17) / 17.f;
    for (int first = 0; first < g.num_hands(p); first += width) {
      const auto scaled = [&](int j) { return double(reach[j]) * g.flop_scale[o][j]; };
      const auto a = g.flop_totals(p, first / width, reach.data(), [&](int j) { return reach[j]; });
      const auto b = g.flop_totals(p, first / width, reach.data(), scaled);
      for (int i = 0; i < width && first + i < g.num_hands(p); ++i) {
        const int h = first + i;
        const auto hero = combo_mask(g.hands[p][h]);
        double mass = 0, plain = 0, adjusted = 0;
        for (int j = 0; j < g.num_hands(o); ++j) {
          const auto opp = combo_mask(g.hands[o][j]);
          const float n = g.flop_compat[p][g.flop_index(p, h, j)];
          if (hero & opp) {
            if (n != GameTree::kBlockedPair) return false;
            continue;
          }
          double allowed = 0;
          for (const auto& f : g.cfg.subset)
            for (auto pm : g.perm_all) {
              uint64_t board = 0;
              for (int c : f.cards) board |= card_bit(PERM_CARD[pm][c]);
              if (!(board & (hero | opp))) allowed += f.weight;
            }
          if (std::abs(n - allowed / (weight * g.perm_all.size())) > 2e-7) return false;
          mass += reach[j];
          plain += reach[j] * n;
          adjusted += scaled(j) * n;
        }
        if (a.total[i] != mass || b.total[i] != mass || a.dealt[i] != plain ||
            std::abs(b.dealt[i] - adjusted) > 1e-12 * (1 + std::abs(adjusted))) return false;
      }
    }
  }
  return true;
}

// #513: a subset of the flops. A pair of hands is dealt the flops that hold none of its four cards, and off
// all flops that is not the same weight for every pair. Without set_zero_sum_subset each player's hand is
// divided by its own mean of the weights, so one pair has two, the two values do not add up to the dead
// money and move apart as the strategies change (2.8 chips of a 150 chip pot with three flops). With it
// the factors of GameTree::flop_scale give a pair one weight, with which every hand meets its whole share
// of the opponent's starting range; the values add up to the dead money before any solving and after
// it, with dead money and without.
static bool flop_subset_one_weight() {
  const char* spots[3][2] = {{"AKs", "AA,72o"}, {"QQ:0.6,T9s,32o:0.4", "AA,KQs,72o"}, {"22+,A2s+,K9s+,QTs+,JTs,ATo+,KJo+", "55+,A8s+,KTs+,QJs,AJo+,KQo"}};
  const char* flops[3] = {"Ks8s7h", "QsJh4d", "9s9h3d"};
  const float weights[3] = {30, 25, 15};
  const int stack = 800;
  bool all = true;
  for (auto& ranges : spots)
    for (int dead : {0, 1000}) {
      GameConfig cfg;
      cfg.preflop = true;
      cfg.collapse_checkdowns = true;
      std::string err;
      for (int p = 0; p < 2; ++p) {
        RangeWeights w;
        if (!parse_range(ranges[p], w, err)) return false;
        for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[p][i] = w[i];
      }
      cfg.pot[0] = 100, cfg.pot[1] = 50, cfg.pot[2] = dead;
      cfg.eff_stack = stack;
      cfg.lines.add = {{250, 250}, {250, 800, 800}, {100, 350, 350}, {100, 350, 800, 800}, {100, 100}};
      {  // every exit short of all-in goes to the flops, with a bet to make there
        GameTree pf;
        if (!pf.build(cfg, err, false)) { std::printf("preflop build: %s\n", err.c_str()); return false; }
        for (const ActionNode* an : pf.anodes) {
          if (!an->preflop_exit || an->line.back() >= stack) continue;
          Schematic sc;
          sc.exit_line = an->line;
          sc.pot[0] = sc.pot[1] = an->line.back();
          sc.pot[2] = dead;
          sc.eff_stack = stack;  // as the tool gives it: the whole stack, with what is in counted in the lines
          const int in = an->line.back();  // a flop line goes on from what is in
          sc.lines.add = {{in, in}, {in, stack, stack}, {stack, stack}};
          cfg.schematics.push_back(sc);
        }
      }
      for (int k = 0; k < 3; ++k) {
        std::vector<int> cards;
        if (!parse_cards(flops[k], cards) || cards.size() != 3) return false;
        cfg.subset.push_back({weights[k], {cards[0], cards[1], cards[2]}});
      }
      // the switch off (the default): no factors, and what the two values add up to at the same four points
      double apart = 0;
      bool unscaled = false;
      {
        GameTree g0;
        if (!g0.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
        unscaled = g0.flop_scale[0].empty() && g0.flop_scale[1].empty();
        Solver s0(g0);
        int t0 = 0;
        for (int upto : {0, 1, 4, 30}) {
          for (; t0 < upto;) s0.iterate(++t0);
          const RootStats st = s0.root_stats();
          apart = std::max(apart, std::abs(st.ev[0] + st.ev[1] - dead));
        }
      }
      cfg.zero_sum_subset = true;
      GameTree g;
      if (!g.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
      if (dead == 0 && !check_flop_weights(g)) return false;
      // the factors: one weight a pair, uneven as the subset is, and every hand's weights against the
      // opponent's range add up to its share of the range; hands a suit symmetry exchanges have one factor
      double share = 0, least = 1e30, most = 0;
      bool same = true;
      for (int p = 0; p < 2; ++p)
        for (int h = 0; h < g.num_hands(p); ++h) {
          double dealt = 0, met = 0;
          for (int j = 0; j < g.num_hands(1 - p); ++j) {
            if (combo_mask(g.hands[p][h]) & combo_mask(g.hands[1 - p][j])) continue;
            const double n = g.flop_compat[p][g.flop_index(p, h, j)];
            const double w = n * g.flop_scale[p][h] * g.flop_scale[1 - p][j];
            if (g.init_reach[1 - p][j] > 0 && g.init_reach[p][h] > 0) least = std::min(least, w), most = std::max(most, w);
            dealt += g.init_reach[1 - p][j] * w;
            met += g.init_reach[1 - p][j];
          }
          if (met > 0 && dealt > 0) share = std::max(share, std::abs(dealt / met - 1));
          for (uint8_t pm : g.perm_all) same = same && g.flop_scale[p][g.perm_hand[p][pm][h]] == g.flop_scale[p][h];
        }
      // the values: before any solving, and as the strategies move
      Solver s(g);
      double off = 0, exploitable = 0;
      int t = 0;
      for (int upto : {0, 1, 4, 30}) {
        for (; t < upto;) s.iterate(++t);
        const RootStats st = s.root_stats();
        off = std::max(off, std::abs(st.ev[0] + st.ev[1] - dead));
        exploitable = st.exploitability;
      }
      // On wide ranges, using the default deal for best response alone
      // leaves a gap of over 14 chips here, against about 0.45 with the same deal.
      if (&ranges == &spots[2] && dead == 1000 && !(exploitable < 4)) return false;
      if (&ranges == &spots[0] && dead == 0) {
        // A consistent deal for EV alone can pass the sum check even if CFR or
        // best response uses different weights. Both must see the same game.
        for (; t < 1000;) s.iterate(++t);
        const double gap = s.root_stats().exploitability;
        std::printf("[flop subset] gap at %d steps %.6f\n", t, gap);
        if (!(gap >= -0.002 && gap < 0.25)) return false;
      }
      // Under ICM each half of the undealt dead money is worth what winning that many chips is worth to the
      // player. Where a chip is worth a chip that is the game above, and where it is worth two the two
      // values add up to twice the dead money: not so with the halves left out, or counted in chips. And
      // where it is worth one to the one player and three to the other, each value in the player's own
      // chips: not so with a half valued as the other player's.
      const double worths[3][2] = {{1, 1}, {2, 2}, {1, 3}};
      double icm_off[3] = {0, 0, 0};
      for (int k = 0; k < 3; ++k) {
        PayoffModel pm;
        pm.icm.enabled = true;
        pm.icm.stacks[0] = pm.icm.stacks[1] = 10000;
        for (int p = 0; p < 2; ++p) pm.icm.points[p] = {{0.0, 0.0}, {20000.0, 20000.0 * worths[k][p]}};
        GameTree gi;
        gi.set_payoff(pm);
        if (!gi.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
        Solver si(gi);
        int ti = 0;
        for (int upto : {0, 1, 4, 30}) {
          for (; ti < upto;) si.iterate(++ti);
          const RootStats st = si.root_stats();
          icm_off[k] = std::max(icm_off[k], std::abs(st.ev[0] / worths[k][0] + st.ev[1] / worths[k][1] - dead));
        }
      }
      // Which chips: the ones on top of the stack the player starts with. A chip won is worth two here and
      // a chip lost one, and the second table differs from the first only where no stack of this game ends
      // (under 1,000, and between a lost all-in and the largest fold), so the two
      // have to give the same values: not so with a half valued from an empty stack, or as chips lost.
      double icm_moved = 0;
      {
        double ev[2][4][2];
        for (int k = 0; k < 2; ++k) {
          PayoffModel pm;
          pm.icm.enabled = true;
          for (int p = 0; p < 2; ++p) {
            const double stack = pm.icm.stacks[p] = p ? 12000 : 10000;
            if (k == 0) pm.icm.points[p] = {{0, 0}, {stack, stack}, {20000, 40000 - stack}};
            else pm.icm.points[p] = {{0, 500}, {1000, 1000}, {stack - 800, stack - 800}, {stack - 500, stack - 700},
                                     {stack - 350, stack - 350}, {stack, stack}, {20000, 40000 - stack}};
          }
          GameTree gi;
          gi.set_payoff(pm);
          if (!gi.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
          Solver si(gi);
          int ti = 0, at = 0;
          for (int upto : {0, 1, 4, 30}) {
            for (; ti < upto;) si.iterate(++ti);
            const RootStats st = si.root_stats();
            ev[k][at][0] = st.ev[0], ev[k][at++][1] = st.ev[1];
          }
        }
        for (int at = 0; at < 4; ++at)
          for (int p = 0; p < 2; ++p) icm_moved = std::max(icm_moved, std::abs(ev[0][at][p] - ev[1][at][p]));
      }
      const bool ok = g.perm_all.size() > 1 && same && unscaled && most - least > 0.01 && share < 1e-5 && off < 2e-3 &&
                      exploitable >= -2e-3 && icm_off[0] < 2e-3 && icm_off[1] < 2e-3 && icm_off[2] < 2e-3 && icm_moved < 2e-3;
      std::printf("[flop subset] %s v %s, 3 flops, dead %d, set_zero_sum_subset on: a pair's weight %.3f to %.3f, one for both "
                  "players; a hand's weights add up to its share of the range to %.1e, %s factor for hands that are one hand; the "
                  "two values add up to the dead money to %.5f at four points of a solve (exploitable for %.3f at the last; "
                  "with the switch off, %s factors, to %.3f); under ICM, each value in the player's own chips, they add "
                  "up to it to %.5f with a chip worth a chip, %.5f with a chip worth two, %.5f with one worth one to "
                  "the big blind and three to the small blind; with a chip won worth two and one lost worth one, the values "
                  "move by %.5f with the table where no stack ends  %s\n",
                  ranges[0], ranges[1], dead, least, most, share, same ? "one" : "NOT ONE", off, exploitable,
                  unscaled ? "no" : "SOME", apart, icm_off[0], icm_off[1], icm_off[2], icm_moved, ok ? "OK" : "FAILED");
      all = all && ok;
      if (&ranges == &spots[0] && dead == 0) {
        // Some pairs cannot see this flop. Equal factors for equivalent hands
        // still matter even if the requested margins are infeasible.
        for (int p = 0; p < 2; ++p)
          if (!parse_range(p ? "AA,KK,72o" : "AKs,KK,QQ", cfg.range[p], err)) return false;
        std::vector<int> cards;
        if (!parse_cards("AsAhKd", cards)) return false;
        cfg.subset = {{1, {cards[0], cards[1], cards[2]}}};
        GameTree sparse;
        if (!sparse.build(cfg, err)) return false;
        for (int p = 0; p < 2; ++p)
          for (int h = 0; h < sparse.num_hands(p); ++h)
            for (uint8_t pm : sparse.perm_all) {
              float v = sparse.flop_scale[p][h];
              if (!std::isfinite(v) || v != sparse.flop_scale[p][sparse.perm_hand[p][pm][h]]) return false;
            }
        // Each flop deals just one of the two disjoint pairs. Reversing the
        // range weights makes the two requested margins incompatible.
        if (!parse_range("AsAc,2s2c:0.1", cfg.range[0], err) ||
            !parse_range("KsKc:0.1,3s3c", cfg.range[1], err)) return false;
        cfg.subset.clear();
        for (auto flop : {"AsKsQd", "2s3s4d"}) {
          if (!parse_cards(flop, cards)) return false;
          cfg.subset.push_back({1, {cards[0], cards[1], cards[2]}});
        }
        GameTree disconnected;
        if (!disconnected.build(cfg, err)) return false;
        if (!check_flop_weights(disconnected)) return false;
        Solver disjoint(disconnected);
        disjoint.iterate(1);
        const auto stats = disjoint.root_stats();
        if (!(std::abs(stats.ev[0] + stats.ev[1]) < 0.002 && std::isfinite(stats.exploitability))) return false;
      }
    }
  return all;
}

// #494: a preflop tree's exits to its flops. A level of runout sets (flop all-ins and check-downs, turn
// ones) gets the outcome tables when they are smaller than the boards the tree can then do without, and
// those boards are never built. Three trees, one for each outcome: betting through the flop with every
// hand (flop tables, no boards), through the turn with every hand (boards: 49 turn tables per flop would
// be five times their size), through the turn with narrow ranges (tables at both levels). In each, every
// pre-river showdown is valued as built and then on its boards, restored for the comparison; a table
// filled without boards has to hold the very counts the boards give; the memory count has to be the
// boards and tables there are; and under ICM, which the tables cannot serve, the tree has to answer as
// one built under ICM does.
static bool preflop_runout_tables() {
  struct Spot {
    const char* name;
    const char* range;   // empty: every hand
    const char* range2;  // the second player's, null: the same (then a table's two sides list the same hands)
    std::vector<std::vector<int>> flop_lines;  // bets from an exit with 250 in from each player
    int want_tables;                           // bit 0: flop sets, bit 1: turn sets
    int ask = -1;                              // GameTree::allin_plan: the tables asked for, not chosen
    int room = -1;                             // GameTree::table_limit: what the tree with these tables takes,
    int64_t slack = 0;                         // and this many bytes more
  } spots[] = {
      {"flop bets, all hands", "", nullptr, {{250, 500, 1100}, {500, 1100}}, 1},
      {"turn bets, all hands", "", nullptr, {{250, 500, 500, 1000}, {250, 250, 500, 10000}, {250, 10000}}, 0},
      {"turn bets, narrow", "TT+,AJs+,KQs,AQo+,76s,65s", nullptr,
       {{250, 500, 500, 1000}, {250, 250, 500, 10000}, {250, 10000}}, 3},
      // #496: the same hands on both sides make the tables compact ones (a triangle over the hands the
      // board leaves), which the three spots above have where they have tables; here they are asked for
      // at both levels with every hand, and at the turn level only
      {"turn bets, all, asked", "", nullptr, {{250, 500, 500, 1000}, {250, 250, 500, 10000}, {250, 10000}}, 3, 3},
      {"turn bets, all, turn only", "", nullptr, {{250, 500, 500, 1000}, {250, 250, 500, 10000}, {250, 10000}}, 2, 2},
      // with a memory limit: tables at both levels when the tree with them is within it, to the byte;
      // one byte short or with no room, the smallest tree
      {"turn bets, all, room", "", nullptr, {{250, 500, 500, 1000}, {250, 250, 500, 10000}, {250, 10000}}, 3, -1, 3, 0},
      {"turn bets, all, 1 short", "", nullptr, {{250, 500, 500, 1000}, {250, 250, 500, 10000}, {250, 10000}}, 0, -1, 3, -1},
      {"turn bets, all, no room", "", nullptr, {{250, 500, 500, 1000}, {250, 250, 500, 10000}, {250, 10000}}, 0, -1, 3,
       INT64_MIN / 2},
      // a limit takes no table from a tree that is smallest with them
      {"turn bets, narrow, no room", "TT+,AJs+,KQs,AQo+,76s,65s", nullptr,
       {{250, 500, 500, 1000}, {250, 250, 500, 10000}, {250, 10000}}, 3, -1, 3, INT64_MIN / 2},
      // unequal ranges: the second player holds hands the first does not (and the other way round in
      // the last), so its side of a table is ranked for itself and not copied from the first's
      {"flop bets, narrow v all", "TT+,AJs+,KQs,AQo+,76s,65s", "", {{250, 500, 1100}, {500, 1100}}, 1},
      {"turn bets, two ranges", "22+,A2s+,KTs+,AKo", "TT+,AJs+,KQs,AQo+,76s,65s",
       {{250, 500, 500, 1000}, {250, 250, 500, 10000}, {250, 10000}}, 3},
  };
  const int flops[3][3] = {{parse_card("Qs"), parse_card("4h"), parse_card("2s")},
                           {parse_card("Js"), parse_card("8h"), parse_card("4d")},
                           {parse_card("7s"), parse_card("7h"), parse_card("3d")}};
  uint64_t rng = 0x9e3779b97f4a7c15ull;
  auto unit = [&] {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return static_cast<float>(rng >> 40) / static_cast<float>(1 << 24);
  };
  bool ok = true;
  for (const Spot& sp : spots) {
    GameConfig cfg;
    cfg.preflop = true;
    cfg.collapse_checkdowns = true;
    std::string err;
    for (int p = 0; p < 2; ++p) {
      const char* text = p && sp.range2 ? sp.range2 : sp.range;
      RangeWeights w;
      if (*text) {
        if (!parse_range(text, w, err)) return false;
      } else {
        w.fill(1.0f);
      }
      for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[p][i] = w[i];
    }
    cfg.pot[0] = 100, cfg.pot[1] = 50;
    cfg.eff_stack = 10000;
    cfg.lines.add = {{250, 250}, {10000, 10000}};
    {  // the exit after the call of 250 gets the flop tree
      GameTree pf;
      if (!pf.build(cfg, err, false)) { std::printf("preflop build: %s\n", err.c_str()); return false; }
      for (const ActionNode* an : pf.anodes) {
        if (!an->preflop_exit || an->line != std::vector<int32_t>{250, 250}) continue;
        Schematic sc;
        sc.exit_line = an->line;
        sc.pot[0] = sc.pot[1] = 250;
        sc.eff_stack = 10000;
        sc.lines.add = sp.flop_lines;
        cfg.schematics.push_back(sc);
      }
    }
    if (cfg.schematics.size() != 1) { std::printf("no exit found\n"); return false; }
    for (auto& f : flops) cfg.subset.push_back({1.0f, {f[0], f[1], f[2]}});
    uint64_t limit = 0;
    if (sp.room >= 0) {
      GameTree m;
      m.allin_plan = sp.room;
      if (!m.build(cfg, err, false)) return false;
      limit = static_cast<uint64_t>(std::max<int64_t>(1, static_cast<int64_t>(m.memory_bytes_for(true)) + sp.slack));
    }
    GameTree g;
    g.allin_plan = sp.ask;
    g.table_limit = limit;
    if (!g.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
    // what was planned, and that nothing is kept that nobody reads
    int sets[2] = {0, 0}, tabled[2] = {0, 0}, boards[2] = {0, 0}, unbuilt = 0, compact = 0;
    uint64_t table_bytes = 0;
    for (const AllinRunouts& ar : g.allins) {
      if (ar.exact) continue;
      const int lvl = ar.cards.size() == 4;
      ++sets[lvl];
      tabled[lvl] += ar.table;
      boards[lvl] += !ar.boards.empty();
      unbuilt += ar.table && !ar.built();
      compact += !ar.live.empty();
      // a compact table: the pairs of the hands its cards leave, each pair once
      const size_t n = ar.live.size(), pairs = n * (n - (n > 0)) / 2;
      unbuilt += !ar.live.empty() && (ar.tri8.size() + ar.tri16.size() != pairs || !ar.e2.empty() || !ar.e2b.empty());
      table_bytes += ar.e2.size() * 2 + ar.e2b.size() + ar.tri16.size() * 2 + ar.tri8.size() + ar.live.size() * 2;
    }
    bool plan = unbuilt == 0;
    for (int lvl = 0; lvl < 2; ++lvl) {
      const bool t = (sp.want_tables >> lvl) & 1;
      plan = plan && tabled[lvl] == (t ? sets[lvl] : 0) && boards[lvl] == (t ? 0 : sets[lvl]);
    }
    plan = plan && sets[0] == 3 && (sp.flop_lines.size() == 2 ? sets[1] == 0 : sets[1] > 3 * 20);  // flop bets: two lines
    // compact where the two players hold the same hands, and only there
    plan = plan && compact == (sp.range2 ? 0 : tabled[0] + tabled[1]) && g.compact_tables() == !sp.range2;
    const size_t kept = g.showdowns.size();
    if (sp.want_tables & 1 && (sets[1] == 0 || sp.want_tables & 2)) plan = plan && kept == 0;
    // the memory count: the tables built are the tables counted, before the storage as after it
    GameTree dry;
    dry.allin_plan = sp.ask;
    dry.table_limit = limit;
    if (!dry.build(cfg, err, false)) return false;
    const bool counted = dry.memory_bytes_for(true) == g.memory_bytes_for(true) && dry.showdowns.size() == kept;
    uint64_t dry_tables = 0;
    for (const AllinRunouts& ar : dry.allins)
      if (ar.table) dry_tables += dry.allin_table_bytes(ar);
    // values as built
    Solver s(g);
    struct Val {
      uint32_t node;
      int p;
      std::vector<float> ro, v;
    };
    std::vector<Val> vals;
    // #507: a byte table's sums on whole-number reaches or on the floats, as allin_digits says. Each value
    // of such a table is taken both ways: they differ as two orders of the same float sums do; and where
    // the reaches have no whole-number form the floats are used, to the bit.
    long digit_vals = 0, digit_bad = 0, digit_same = 0, digit_fallback_bad = 0;
    double digit_worst = 0;
    for (uint32_t ni = 0; ni < g.nodes.size(); ++ni) {
      const GNode& n = g.nodes[ni];
      if (n.kind != ANodeKind::Showdown || n.board_len == 5 || g.allins[n.aux].exact) continue;
      if (vals.size() >= 40 && unit() < 0.7f) continue;  // every hand: 4 ms a board-by-board value
      for (int p = 0; p < 2; ++p) {
        // as the deal hands them down: no reach on a hand holding a card of the board, whose own
        // value nobody reads
        Val v{ni, p, std::vector<float>(g.num_hands(1 - p)), std::vector<float>(g.num_hands(p))};
        for (float& x : v.ro) x = unit() < 0.3f ? 0.0f : unit();
        for (uint8_t c : g.allins[n.aux].cards)
          for (uint16_t h : g.hands_with_card[1 - p][c]) v.ro[h] = 0.0f;
        s.showdown_value(n, p, v.ro.data(), v.v.data());
        if (!g.allins[n.aux].tri8.empty()) {
          uint64_t bm = 0;
          for (uint8_t c : g.allins[n.aux].cards) bm |= card_bit(c);
          auto valued = [&](bool digits, const std::vector<float>& ro) {
            std::vector<float> out(v.v.size());
            s.allin_digits = digits;
            s.showdown_value(n, p, ro.data(), out.data());
            return out;
          };
          const std::vector<float> on = valued(true, v.ro), off = valued(false, v.ro);
          double mag = 0;
          for (float x : off) mag = std::max(mag, std::fabs(static_cast<double>(x)));
          bool same = true;
          for (size_t h = 0; h < off.size(); ++h) {
            if (combo_mask(g.hands[p][h]) & bm) continue;
            const double d = std::fabs(static_cast<double>(on[h]) - off[h]) / (1.0 + mag);
            digit_worst = std::max(digit_worst, d);
            // the float sums are within 2e-6 of sums in doubles on these shapes, and the whole-number sums
            // as near (the review's measure; the largest difference between the two here is 3e-7)
            digit_bad += d > 2e-6;
            same = same && on[h] == off[h];
          }
          ++digit_vals;
          digit_same += same;
          // a reach below zero (a solve has none) and no reach at all: the floats, whatever allin_digits says
          std::vector<float> odd = v.ro, none(v.ro.size(), 0.0f);
          for (float& x : odd)
            if (x > 0.0f) { x = -x; break; }
          digit_fallback_bad += !same_bytes(valued(true, odd), valued(false, odd)) || !same_bytes(valued(true, none), valued(false, none));
          s.allin_digits = Solver(g).allin_digits;  // as built
        }
        vals.push_back(std::move(v));
      }
    }
    // the same on the boards
    // #507: the whole numbers of a set of reaches are the calling thread's own. Every value again, many
    // at once on the pool's threads: each as it was alone, to the bit.
    long at_once_bad = 0;
    for (int round = 0; round < 5; ++round) {
      std::vector<std::vector<float>> at_once(vals.size());
      std::function<void(int)> again = [&](int i) {
        at_once[i].resize(vals[i].v.size());
        s.showdown_value(g.nodes[vals[i].node], vals[i].p, vals[i].ro.data(), at_once[i].data());
      };
      pool().parallel_for(static_cast<int>(vals.size()), again);
      for (size_t i = 0; i < vals.size(); ++i) at_once_bad += !same_bytes(at_once[i], vals[i].v);
    }
    struct Tables {
      std::vector<uint16_t> e2, live;
      std::vector<uint8_t> e2b;
      std::vector<int16_t> tri16;
      std::vector<int8_t> tri8;
      bool operator==(const Tables&) const = default;
    };
    auto take = [](AllinRunouts& ar) {
      Tables t{std::move(ar.e2), std::move(ar.live), std::move(ar.e2b), std::move(ar.tri16), std::move(ar.tri8)};
      ar.e2.clear(), ar.live.clear(), ar.e2b.clear(), ar.tri16.clear(), ar.tri8.clear();
      return t;
    };
    std::vector<Tables> first;
    for (AllinRunouts& ar : g.allins) first.push_back(take(ar));
    if (&sp == &spots[0] && gpu_available()) {
      g.gpu_tables = true;
      g.build_allin_tables();
      for (size_t i = 0; i < g.allins.size(); ++i)
        if (take(g.allins[i]) != first[i]) {
          std::printf("GPU flop table differs at set %zu\n", i);
          return false;
        }
      g.gpu_tables = false;
    }
    // what the boards will add is known before they are built (the memory check of set_icm): never
    // more than they do add, and most of it (the strength groups are what the count leaves out)
    const uint64_t missing = g.allin_boards_missing_bytes(), before_boards = g.memory_bytes_for(true);
    g.restore_allin_boards();
    const uint64_t added = g.memory_bytes_for(true) - before_boards;
    // (turn tables alone leave no board out: the flop sets of these flops read every one of them)
    const bool foreseen = g.allin_boards_missing_bytes() == 0 && missing <= added && added <= missing + missing / 2 &&
                          (missing > 0) == (tabled[0] > 0);
    g.build_allin_tables();  // from the boards now
    long same_counts = 0, sets_tabled = 0;
    for (size_t i = 0; i < g.allins.size(); ++i) {
      if (!g.allins[i].table) continue;
      ++sets_tabled;
      const bool built = g.allins[i].built();
      Tables again = take(g.allins[i]);
      same_counts += built && again == first[i];
      g.allins[i].e2 = std::move(again.e2), g.allins[i].live = std::move(again.live), g.allins[i].e2b = std::move(again.e2b);
      g.allins[i].tri16 = std::move(again.tri16), g.allins[i].tri8 = std::move(again.tri8);
    }
    s.allin_tables = false;
    long bad = 0;
    double worst = 0;
    for (const Val& v : vals) {
      std::vector<float> b(v.v.size());
      const GNode& n = g.nodes[v.node];
      s.showdown_value(n, v.p, v.ro.data(), b.data());
      uint64_t bm = 0;
      for (uint8_t c : g.allins[n.aux].cards) bm |= card_bit(c);
      double mag = 0;
      for (float x : b) mag = std::max(mag, std::fabs(static_cast<double>(x)));
      for (size_t h = 0; h < b.size(); ++h) {
        if (combo_mask(g.hands[v.p][h]) & bm) continue;
        const double d = std::fabs(static_cast<double>(v.v[h]) - b[h]) / (1.0 + mag);
        worst = std::max(worst, d);
        if (d > 2e-5) ++bad;  // float32 sums in two orders, as in allin_tables_match
      }
    }
    // ICM: turned on after the build, the tree answers as one built under it (boards, the same sums)
    PayoffModel pm;
    pm.icm.enabled = true;
    pm.icm.stacks[0] = pm.icm.stacks[1] = 10000;
    for (int p = 0; p < 2; ++p) pm.icm.points[p] = {{0.0, 0.0}, {10000.0, 50.0}, {20000.0, 80.0}};
    // The one built under it is asked for tables everywhere, with all the room: it gets none (a table
    // cannot say what a runout pays under ICM, and a set with a table and no boards would be worth 0).
    GameTree gi, gj;
    gi.set_payoff(pm);
    gi.allin_plan = 3;
    gi.table_limit = ~uint64_t(0);
    if (!gi.build(cfg, err) || !gj.build(cfg, err)) return false;
    gj.set_payoff(pm);
    Solver si(gi), sj(gj);
    long icm_bad = 0, icm_n = 0;
    bool icm_boards = gi.showdowns.size() == gj.showdowns.size() && gi.nodes.size() == gj.nodes.size();
    for (const AllinRunouts& ar : gj.allins) icm_boards = icm_boards && (ar.exact || !ar.boards.empty());
    for (const AllinRunouts& ar : gi.allins) icm_boards = icm_boards && (ar.exact || (!ar.table && !ar.built() && !ar.boards.empty()));
    for (size_t k = 0; k < vals.size() && k < 12 && icm_boards; ++k) {
      const Val& v = vals[k];
      std::vector<float> a(v.v.size()), b(v.v.size());
      si.showdown_value(gi.nodes[v.node], v.p, v.ro.data(), a.data());
      sj.showdown_value(gj.nodes[v.node], v.p, v.ro.data(), b.data());
      icm_bad += a != b;
      ++icm_n;
    }
    // (values on whole numbers are not the floats' to the bit: were they all, the switch would do nothing)
    const bool compact8 = (sp.want_tables & 2) && !sp.range2;
    const bool digits_ok = digit_bad == 0 && digit_fallback_bad == 0 && at_once_bad == 0 && (compact8 ? digit_vals > 0 && digit_same < digit_vals : digit_vals == 0);
    const bool good = plan && counted && foreseen && dry_tables == table_bytes && same_counts == sets_tabled && bad == 0 &&
                      !vals.empty() && icm_boards && icm_bad == 0 && icm_n > 0 && digits_ok;
    std::printf("[preflop runouts] %-24s %d+%d sets, %d+%d with tables (%.1f MB), %zu boards kept: plan %s, memory count %s, boards to come %.1f MB counted / %.1f MB added %s, "
                "%ld/%ld tables equal the boards' counts, %zu values worst relative difference %.2e (%ld bad), ICM %ld/%ld equal, "
                "%ld values of byte tables on whole-number reaches against floats: worst %.2e (%ld bad, %ld without a form not the floats'), "
                "%ld of the values not the same when many threads take theirs at once %s\n",
                sp.name, sets[0], sets[1], tabled[0], tabled[1], static_cast<double>(table_bytes) / 1e6, kept,
                plan ? "ok" : "WRONG", counted && dry_tables == table_bytes ? "ok" : "WRONG", static_cast<double>(missing) / 1e6,
                static_cast<double>(added) / 1e6, foreseen ? "ok" : "WRONG", same_counts, sets_tabled,
                vals.size(), worst, bad, icm_n - icm_bad, icm_n, digit_vals, digit_worst, digit_bad, digit_fallback_bad,
                at_once_bad, digits_ok ? "ok" : "WRONG");
    ok = ok && good;
  }
  return ok;
}

// #507: the sums of a byte table on reaches as whole numbers (reach_digits.hpp). What the header says of
// itself is checked to the letter: a reach is its whole number to half a unit, the largest is all the
// units, the sum of a row is the sum of the whole numbers exactly (the dot-product instruction and the
// plain loop alike, at every length from 1 to 300 and the 32 longest there are, which is every way a row
// can end on the blocks of 16 and 32 at both ends of the lengths, and at lengths through the middle), so
// it is off the real sum by no more than half a unit a term; and reaches that have no such form are refused.
static bool reach_digits_sums() {
  uint64_t rng = 0x243f6a8885a308d3ull;
  auto next = [&] {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return rng;
  };
  auto unit = [&] { return static_cast<float>(next() >> 40) / static_cast<float>(1 << 24); };
  struct Kind {
    const char* name;
    float scale;
    int shape;  // 0: one size, 1: six decades, 2: one large and the rest tiny, 3: most without reach, 4: all the same
  } kinds[] = {{"one size", 1.0f, 0},        {"six decades", 1.0f, 1},   {"one large", 1.0f, 2},      {"mostly none", 1.0f, 3},
               {"all the same", 0.37f, 4},   {"very small", 1e-30f, 0},  {"very large", 1e30f, 1},    {"denormal", 1e-41f, 0}};
  std::vector<int> lengths;
  for (int len = 1; len <= 300; ++len) lengths.push_back(len);
  for (int len : {411, 500, 513, 640, 777, 900, 1000, 1023, 1024, 1025, 1100, 1127, 1128}) lengths.push_back(len);
  for (int len = NUM_COMBOS - 31; len <= NUM_COMBOS; ++len) lengths.push_back(len);
  static ReachDigits q;
  std::vector<float> r(NUM_COMBOS);
  std::vector<int8_t> row(NUM_COMBOS);
  bool ok = true;
  for (const Kind& k : kinds) {
    long sums = 0, wrong_digits = 0, wrong_whole = 0, wrong_sum = 0;
    double worst = 0.0;  // of a sum's error, in the half units a term that are allowed
    for (int round = 0; round < 40; ++round) {
      const int n = round < 4 ? NUM_COMBOS : 1 + static_cast<int>(next() % NUM_COMBOS);
      for (int i = 0; i < n; ++i) {
        const float u = unit();
        r[i] = k.shape == 1   ? std::pow(10.0f, -6.0f * u)
               : k.shape == 2 ? (i == n / 2 ? 1.0f : 1e-7f * u)
               : k.shape == 3 ? (unit() < 0.9f ? 0.0f : 0.05f + u)
               : k.shape == 4 ? 1.0f
                              : u;
        r[i] *= k.scale;
      }
      if (k.shape == 3 || k.shape == 0) r[next() % n] = k.scale;  // some reach, whatever was drawn
      if (!q.set(r.data(), n)) { ++wrong_digits; continue; }
      float mx = 0.0f;
      for (int i = 0; i < n; ++i) mx = std::max(mx, r[i]);
      // each reach is its whole number to half a unit, the largest all of them, none is negative,
      // no reach is no units, and what a block reads beyond the last hand is zero
      wrong_digits += std::fabs(q.unit * kReachUnits / mx - 1.0) > 1e-12;
      for (int i = 0; i < n; ++i) {
        const double at = static_cast<double>(r[i]) / mx * kReachUnits;
        const int32_t w = q.whole(i);
        wrong_whole += std::fabs(w - at) > 0.5 + 1e-6 || w < 0 || w > kReachUnits || (r[i] == 0.0f && w != 0) || (r[i] == mx && w != kReachUnits);
      }
      for (int d = 0; d < 3; ++d)
        for (int i = n; i < n + 16; ++i) wrong_digits += q.d[d][i] != 0;
      // rows as a table has them (counts up to 44 either way) and as bytes can be (to -128 and 127)
      for (int wide = 0; wide < 2; ++wide) {
        for (int i = 0; i < n; ++i) row[i] = static_cast<int8_t>(wide ? static_cast<int>(next() % 256) - 128 : static_cast<int>(next() % 89) - 44);
        if (round == 5) std::fill(row.begin(), row.end(), static_cast<int8_t>(wide ? -128 : 127));
        for (int len : lengths) {
          if (len > n) continue;
          int64_t exact = 0;
          double real = 0.0, terms = 0.0;
          for (int j = 0; j < len; ++j) {
            exact += static_cast<int64_t>(q.whole(j)) * row[j];
            real += static_cast<double>(r[j]) * row[j];
            terms += std::abs(static_cast<int>(row[j]));
          }
          const int64_t fast = tri_dot_digits(q, row.data(), len), plain = tri_dot_digits_plain(q, row.data(), len);
          wrong_sum += fast != exact || plain != exact;
          const double off = std::fabs(static_cast<double>(fast) * q.unit - real), allowed = 0.5 * q.unit * terms;
          if (terms > 0) worst = std::max(worst, off / allowed);
          wrong_sum += off > allowed * (1.0 + 1e-9) + 1e-12 * std::fabs(real);
          ++sums;
        }
      }
    }
    const bool good = wrong_digits == 0 && wrong_whole == 0 && wrong_sum == 0 && sums > 0;
    std::printf("[reach digits] %-12s %ld sums: %ld wrong (the largest error %.2f of the half unit a term allowed), %ld reaches off their whole number, %ld other faults %s\n",
                k.name, sums, wrong_sum, worst, wrong_whole, wrong_digits, good ? "ok" : "WRONG");
    ok = ok && good;
  }
  // no such form: nobody has reach, a reach below zero, not a number, without end, a sum without end
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  const float cases[][3] = {{0.0f, 0.0f, 0.0f}, {0.5f, -1e-20f, 0.25f}, {0.5f, nan, 0.25f}, {0.5f, inf, 0.25f}, {3e38f, 3e38f, 0.0f}, {-0.0f, 0.0f, 0.0f}};
  int refused = 0;
  for (const auto& c : cases) refused += !q.set(c, 3);
  const float fine[3] = {0.0f, -0.0f, 1e-45f};  // a zero with a sign is a zero; the smallest float there is
  const bool taken = q.set(fine, 3) && q.whole(0) == 0 && q.whole(1) == 0 && q.whole(2) == kReachUnits;
  std::printf("[reach digits] %d of 6 sets of reaches without such a form refused, the smallest reach there is taken: %s\n", refused,
              refused == 6 && taken ? "ok" : "WRONG");
  return ok && refused == 6 && taken;
}

// #484: with collapse_checkdowns a subtree in which nobody has a choice left is one showdown node on the
// runouts. It has to be worth what the one-action nodes were: every collapsed node is compared with the
// subtree it replaces under random opponent reaches, the roots under the uniform start, and then both
// trees are solved. The two solves do not follow the same path (a hand that wins the same pot by betting
// into folds as by checking has a regret of exactly zero, and rounding then decides its next strategy),
// so after solving they are compared through what the theory guarantees: each solve brackets the value
// of the game between what its two best responses get, and the brackets of two solves of the same game
// have to overlap. A tree without such a subtree must not change at all.
static bool checkdowns_collapse() {
  struct Spot {
    const char* name;
    const char* board;
    bool iso;
    std::vector<std::vector<int>> lines;
  } spots[] = {
      {"flop tree, flop bets only", "KhQs7d", true, {{0, 50, 150, 150}, {50, 150, 400}, {0, 0}}},
      {"flop tree, no isomorphism", "Kh9h4h", false, {{0, 50, 150, 150}, {50, 50}, {0, 0}}},
      {"flop tree, flop and turn bets", "KhQs7d", true, {{0, 50, 50, 50, 150, 400, 400}, {50, 150, 150, 250, 250}, {0, 0, 0, 100, 100}}},
      {"turn tree, turn bets only", "KhQs7d4c", false, {{0, 50, 150, 150}, {50, 150, 400}, {0, 0}}},
      {"river tree, IP can only check back", "KhQs7d4c2s", false, {{50, 150, 150}, {0, 0}}},
      {"no bets at all", "KhQs7d", true, {{0, 0}}},
  };
  auto config = [](const Spot& sp, bool collapse, GameConfig& cfg) {
    parse_cards(sp.board, cfg.board);
    std::string err;
    RangeWeights w;
    if (!parse_range("AA,KK,QQ,JJ,TT,99,77,44,AK,AQ,AJ,KQ,KJ,QJ,JT,T9s,98s,87s,A5s,K5s", w, err)) return false;
    for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = w[i];
    if (!parse_range("AA,KK,QQ,JJ,TT,88,77,55,AK,AQ,KQ,KT,QJ,QT,JT,J9s,T9s,65s,A4s", w, err)) return false;
    for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[1][i] = w[i];
    cfg.pot[2] = 100;
    cfg.eff_stack = 400;
    cfg.iso_flop = sp.iso;
    cfg.lines.add = sp.lines;
    cfg.collapse_checkdowns = collapse;
    return true;
  };
  bool ok = true;
  uint64_t rng = 0x13198a2e03707344ull;
  auto unit = [&] {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return static_cast<float>(rng >> 40) / static_cast<float>(1 << 24);
  };
  for (const Spot& sp : spots) {
    GameConfig c1, c2;
    if (!config(sp, false, c1) || !config(sp, true, c2)) return false;
    GameTree g1, g2;
    std::string err;
    if (!g1.build(c1, err) || !g2.build(c2, err)) { std::printf("build: %s\n", err.c_str()); return false; }
    const bool shape = g1.checkdowns == 0 && g2.checkdowns > 0 && g2.nodes.size() < g1.nodes.size() &&
                       g2.storage_floats < g1.storage_floats;
    Solver s1(g1), s2(g2);
    // Node by node: the two trees are the same down to each collapsed node.
    long compared = 0, bad = 0;
    double worst = 0;
    {
      Solver w1(g1);
      w1.parallel = false;
      // (node in g1, node in g2, cards dealt on the way: no hand holding one of them reaches the node)
      std::vector<std::tuple<uint32_t, uint32_t, std::vector<uint8_t>>> todo;
      todo.push_back({0, 0, {}});
      while (!todo.empty()) {
        const auto [i1, i2, dealt] = todo.back();
        todo.pop_back();
        const GNode& n1 = g1.nodes[i1];
        const GNode& n2 = g2.nodes[i2];
        if (n1.kind == n2.kind) {
          if (n1.kind != ANodeKind::Decision && n1.kind != ANodeKind::Chance) continue;
          if (n1.num_children != n2.num_children) { ++bad; continue; }
          for (uint32_t k = 0; k < n1.num_children; ++k) {
            std::vector<uint8_t> d = dealt;
            if (n1.kind == ANodeKind::Chance) d.push_back(g1.chances[n1.aux].cards[k]);
            todo.push_back({n1.first_child + k, n2.first_child + k, d});
          }
          continue;
        }
        if (n2.kind != ANodeKind::Showdown) { ++bad; continue; }
        for (int p = 0; p < 2; ++p) {
          const int Hp = g1.num_hands(p), Ho = g1.num_hands(1 - p);
          std::vector<float> rp(Hp, 1.0f), ro(Ho), x(Hp), y(Hp);
          for (float& v : ro) v = unit() < 0.3f ? 0.0f : unit();
          for (uint8_t c : dealt)
            for (uint16_t h : g1.hands_with_card[1 - p][c]) ro[h] = 0.0f;
          w1.walk(Walk::Evaluate, i1, p, rp.data(), ro.data(), x.data());
          s2.showdown_value(n2, p, ro.data(), y.data());
          std::vector<char> live(Hp, 1);  // the same for the player's own hands: their values are not read
          for (uint8_t c : dealt)
            for (uint16_t h : g1.hands_with_card[p][c]) live[h] = 0;
          double mag = 0;
          for (int h = 0; h < Hp; ++h)
            if (live[h]) mag = std::max(mag, std::fabs(static_cast<double>(x[h])));
          for (int h = 0; h < Hp; ++h) {
            if (!live[h]) continue;
            const double d = std::fabs(static_cast<double>(x[h]) - y[h]) / (1.0 + mag);
            worst = std::max(worst, d);
            if (d > 2e-5) ++bad;  // float32 sums in two orders, as in allin_tables_match
          }
          ++compared;
        }
      }
    }
    // pot 100: 1e-3 chips is 1e-5 of the pot
    const RootStats a0 = s1.root_stats(), b0 = s2.root_stats();
    double d0 = std::fabs(a0.exploitability - b0.exploitability);
    for (int p = 0; p < 2; ++p) d0 = std::max({d0, std::fabs(a0.ev[p] - b0.ev[p]), std::fabs(a0.mes[p] - b0.mes[p])});
    for (int t = 1; t <= 60; ++t) {
      s1.iterate(t);
      s2.iterate(t);
    }
    // OOP's value of the game is at most what OOP's best response gets and at least the pot minus what
    // IP's best response gets, for either solve.
    const RootStats a = s1.root_stats(), b = s2.root_stats();
    const double pot = a.ev[0] + a.ev[1];
    const double lo = std::max(pot - a.mes[1], pot - b.mes[1]), hi = std::min(a.mes[0], b.mes[0]);
    const bool good = shape && compared > 0 && bad == 0 && d0 <= 1e-3 && lo <= hi + 1e-3;
    ok &= good;
    std::printf("[checkdowns] %s: nodes %zu -> %zu, rows %llu -> %llu floats, %ld collapsed node/player pairs worst "
                "relative difference %.2e, roots differ by %.1e at the start, value of the game in [%.4f, %.4f] and "
                "[%.4f, %.4f] after 60 iterations: %s\n",
                sp.name, g1.nodes.size(), g2.nodes.size(), static_cast<unsigned long long>(g1.storage_floats),
                static_cast<unsigned long long>(g2.storage_floats), compared, worst, d0, pot - a.mes[1], a.mes[0],
                pot - b.mes[1], b.mes[0], good ? "ok" : "FAILED");
    if (!good) std::printf("  shape %d, bad %ld\n", shape, bad);
  }
  // Every decision down to the river showdowns has two actions or more here: nothing to collapse, and
  // nothing may change.
  {
    Spot sp{"", "KhQs7d4c", false,
            {{0, 0, 0, 0}, {0, 0, 50, 50}, {0, 0, 0, 50, 50},
             {50, 50, 50, 50}, {50, 50, 150, 150}, {50, 50, 50, 150, 150},
             {0, 50, 50, 50, 50}, {0, 50, 50, 150, 150}, {0, 50, 50, 50, 150, 150}}};
    GameConfig c1, c2;
    if (!config(sp, false, c1) || !config(sp, true, c2)) return false;
    GameTree g1, g2;
    std::string err;
    if (!g1.build(c1, err) || !g2.build(c2, err)) { std::printf("build: %s\n", err.c_str()); return false; }
    Solver s1(g1), s2(g2);
    for (int t = 1; t <= 30; ++t) {
      s1.iterate(t);
      s2.iterate(t);
    }
    const bool same = g2.checkdowns == 0 && g1.nodes.size() == g2.nodes.size() && g1.regrets == g2.regrets &&
                      g1.strat == g2.strat && !g1.regrets.empty();
    ok &= same;
    std::printf("[checkdowns] a tree without one is untouched (%zu nodes, %llu collapsed, regrets and sums after 30 "
                "iterations): %s\n",
                g1.nodes.size(), static_cast<unsigned long long>(g2.checkdowns), same ? "identical" : "DIFFER");
  }
  return ok;
}

// #567: every decision with one action reads its player's one shared row, which nothing writes. The layout
// (one row per player, the per-node count saves record, the rounding keys of the old layout) and the row's
// zeros through solving, best-response writes (set_mes), resets, symmetrisation and direct writes, in
// float32 and 16-bit storage.
static bool one_action_rows() {
  bool ok = true;
  for (int mode = 0; mode < 3; ++mode) {  // float32, 16-bit, 16-bit with compact river rows (#568)
    const bool compressed = mode > 0;
    GameConfig cfg;
    parse_cards("KhQs7d", cfg.board);
    std::string err;
    RangeWeights w;
    if (!parse_range("AA,KK,QQ,JJ,TT,99,77,44,AK,AQ,AJ,KQ,KJ,QJ,JT,T9s,98s,87s,A5s,K5s", w, err)) return false;
    for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = w[i];
    if (!parse_range("AA,KK,QQ,JJ,TT,88,77,55,AK,AQ,KQ,KT,QJ,QT,JT,J9s,T9s,65s,A4s", w, err)) return false;
    for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[1][i] = w[i];
    cfg.pot[2] = 100;
    cfg.eff_stack = 400;
    // A checked-down turn and river after the flop raise, no donk bets after the flop bet, and a check-down
    // from the root: one-action decisions of both players on every later street (and a river bet after two
    // checked streets, so there are compact river rows to share the tree with).
    cfg.lines.add = {{0, 50, 150, 150}, {50, 150, 400}, {0, 0}, {50, 50, 50, 100, 100}, {0, 0, 0, 0, 30, 30}};
    GameTree g;
    if (!g.build(cfg, err, false)) { std::printf("build: %s\n", err.c_str()); return false; }
    g.compressed = compressed;
    g.select_rows(mode == 2);
    g.allocate_storage();
    // Layout
    uint64_t shared[2] = {UINT64_MAX, UINT64_MAX}, shared_q[2] = {UINT64_MAX, UINT64_MAX}, own = 0, all = 0,
             forced[2] = {0, 0};
    bool layout = g.round_key.size() == g.num_decisions;  // (empty in a tree where every decision has a choice)
    std::vector<uint32_t> forced_nodes, by_aux(g.num_decisions);
    for (uint32_t ni = 0; ni < g.nodes.size(); ++ni)
      if (g.nodes[ni].kind == ANodeKind::Decision) by_aux[g.nodes[ni].aux] = ni;
    for (uint32_t ni : by_aux) {  // the build's order, in which each decision's rows used to follow the last's
      const GNode& n = g.nodes[ni];
      layout &= g.round_key[n.aux] == static_cast<uint32_t>(all);
      all += g.node_size(n);
      if (!GameTree::shares_row(n)) {
        own += g.node_size(n);
        continue;
      }
      ++forced[n.player];
      forced_nodes.push_back(ni);
      if (shared[n.player] == UINT64_MAX) {
        shared[n.player] = n.storage;
        shared_q[n.player] = g.qo(n);
      }
      layout &= n.storage == shared[n.player] && g.qo(n) == shared_q[n.player];
    }
    const uint64_t shared_floats = (forced[0] ? g.num_hands(0) : 0) + (forced[1] ? g.num_hands(1) : 0);
    layout &= forced[0] > 0 && forced[1] > 0 && g.node_floats == all && g.storage_floats == own + shared_floats &&
              (compressed ? g.regrets_q.size() : g.regrets.size()) == (mode == 2 ? g.storage_q : g.storage_floats) &&
              g.compact_rows == (mode == 2) && (mode != 2 || g.storage_q < g.storage_floats);
    auto zero = [&] {
      for (int p = 0; p < 2; ++p) {
        const size_t H = g.num_hands(p);
        for (size_t i = 0; i < H; ++i) {
          if (compressed ? g.regrets_q[shared_q[p] + i] != 0 || g.strat_q[shared_q[p] + i] != 0
                         : g.regrets[shared[p] + i] != 0.0f || g.strat[shared[p] + i] != 0.0f)
            return false;
        }
      }
      if (compressed)
        for (uint32_t ni : forced_nodes)
          if (g.rscale[g.nodes[ni].aux] != 0.0f || g.sscale[g.nodes[ni].aux] != 0.0f) return false;
      return true;
    };
    Solver s(g);
    for (int t = 1; t <= 40; ++t) s.iterate(t);  // pruning is on from t > 16
    bool zeros = zero();
    // set_mes: best-response walks that store the pure best response at every decision of the player
    s.write_best_response = true;
    for (int p = 0; p < 2; ++p) {
      std::vector<float> out(g.num_hands(p));
      s.walk(Walk::BestResponse, 0, p, g.init_reach[p].data(), g.init_reach[1 - p].data(), out.data());
    }
    s.write_best_response = false;
    zeros &= zero();
    s.reset_strategy_sums();
    s.symmetrize_root_street(0);
    s.symmetrize_root_street(1);
    for (int t = 41; t <= 50; ++t) s.iterate(t);
    // A writer that goes through the accessors (set_strategy, lock_node, combo_lock_node do) changes nothing.
    {
      const GNode& n = g.nodes[forced_nodes.front()];
      std::vector<float> a(g.node_size(n)), b(g.node_size(n));
      float* R = g.regrets_rw(n, compressed ? a.data() : nullptr);
      float* S = g.strat_rw(n, compressed ? b.data() : nullptr);
      std::fill_n(R, g.node_size(n), 1e7f);
      std::fill_n(S, g.node_size(n), 0.25f);
      g.regrets_commit(n, R);
      g.strat_commit(n, S);
      g.regrets_store(n, R);
      g.strat_store(n, S);
    }
    zeros &= zero();
    bool ones = true;
    for (uint32_t ni : forced_nodes) {
      const GNode& n = g.nodes[ni];
      std::vector<float> c(g.num_hands(n.player)), a(c.size());
      s.current_strategy(ni, c.data());
      s.average_strategy(ni, a.data());
      for (size_t h = 0; h < c.size(); ++h) ones &= c[h] == 1.0f && a[h] == 1.0f;
    }
    const double e = s.root_stats().exploitability;  // after the best-response writes and the reset: a number only
    const bool good = layout && zeros && ones && std::isfinite(e);
    ok &= good;
    std::printf("[one-action rows] %s: %llu + %llu one-action decisions share 2 rows, rows %llu -> %llu floats, "
                "layout %s, shared rows %s, strategies %s, exploitability %.3f: %s\n",
                mode == 2 ? "16-bit compact" : compressed ? "16-bit" : "float32", static_cast<unsigned long long>(forced[0]),
                static_cast<unsigned long long>(forced[1]), static_cast<unsigned long long>(g.node_floats),
                static_cast<unsigned long long>(g.storage_floats), layout ? "ok" : "WRONG", zeros ? "zero" : "WRITTEN",
                ones ? "1" : "WRONG", e, good ? "ok" : "FAILED");
  }
  return ok;
}

// #568: compact 16-bit rows on every CPU build. Each compact river row stored and read back gives the floats a
// twin tree with full rows gives (random values, zeros at the dropped hands as a solve leaves them, every
// keep pattern of the tree's river cards), regrets and strategy sums (stochastically rounded, same seed).
static bool compact_rows_roundtrip() {
  GameConfig cfg;
  parse_cards("Qs8s7d", cfg.board);
  std::string err;
  RangeWeights w;
  if (!parse_range("22+,A2s+,K9s+,QTs+,JTs,ATo+,KJo+,76s,65s", w, err)) return false;
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = w[i];
  if (!parse_range("22+,A2s+,K9s+,Q9s+,J9s+,T9s,98s,ATo+,KTo+", w, err)) return false;
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[1][i] = w[i];
  cfg.pot[2] = 60;
  cfg.eff_stack = 300;
  cfg.lines.add = {{0, 20, 20, 60, 60, 300}, {20, 60, 60, 300}, {0, 0, 30, 30, 90, 300}};
  GameTree gc, gf;
  for (GameTree* g : {&gc, &gf}) {
    if (!g->build(cfg, err, false)) { std::printf("build: %s\n", err.c_str()); return false; }
    g->compressed = true;
    g->select_rows(g == &gc);
    g->allocate_storage();
  }
  uint64_t rng = 0x243f6a8885a308d3ull;
  auto unit = [&] {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return static_cast<float>(rng >> 40) / static_cast<float>(1 << 24);
  };
  // Stored last node first, read back after all are stored: a store that ran past its node's rows would show
  // in the node after it.
  std::vector<uint32_t> compact;
  for (uint32_t ni = 0; ni < gc.nodes.size(); ++ni)
    if (gc.nodes[ni].kind == ANodeKind::Decision && gc.nodes[ni].pad) compact.push_back(ni);
  std::sort(compact.begin(), compact.end(), [&](uint32_t x, uint32_t y) { return gc.qo(gc.nodes[x]) > gc.qo(gc.nodes[y]); });
  for (uint32_t ni : compact) {
    const GNode& n = gc.nodes[ni];
    const size_t H = gc.num_hands(n.player), len = gc.node_size(n);
    std::vector<float> r(len), st(len);
    const uint16_t* keep = gc.keep_of(n);
    std::vector<char> kept(H, 0);
    for (size_t j = 0; j < gc.row_len(n); ++j) kept[keep[j]] = 1;
    for (size_t i = 0; i < len; ++i) {
      const bool k = kept[i % H];
      r[i] = k ? (unit() - 0.5f) * 1000.0f : 0.0f;
      st[i] = k ? unit() * 50.0f : 0.0f;
    }
    gc.round_seed = gf.round_seed = static_cast<uint32_t>(ni) * 0x9E3779B1u;
    gc.regrets_store(n, r.data());
    gf.regrets_store(gf.nodes[ni], r.data());
    gc.strat_store(n, st.data());
    gf.strat_store(gf.nodes[ni], st.data());
  }
  long rows = 0, bad = 0;
  auto same = [](const float* x, const float* y, size_t len) {
    for (size_t i = 0; i < len; ++i)
      if (std::bit_cast<uint32_t>(x[i]) != std::bit_cast<uint32_t>(y[i])) return false;
    return true;
  };
  for (uint32_t ni : compact) {
    const GNode& n = gc.nodes[ni];
    const size_t len = gc.node_size(n);
    std::vector<float> a(len), b(len);
    bad += !same(gc.regrets_ro(n, a.data()), gf.regrets_ro(gf.nodes[ni], b.data()), len);
    bad += !same(gc.strat_ro(n, a.data()), gf.strat_ro(gf.nodes[ni], b.data()), len);
    ++rows;
  }
  const bool ok = gc.compact_rows && !gf.compact_rows && gc.storage_q < gf.storage_q && rows > 100 && bad == 0;
  std::printf("[compact rows] %ld compact river nodes, 16-bit rows %llu -> %llu values, stored and read back like full "
              "rows: %ld differ: %s\n",
              rows, static_cast<unsigned long long>(gf.storage_q), static_cast<unsigned long long>(gc.storage_q), bad,
              ok ? "ok" : "FAILED");
  return ok;
}

// Check the lane mapping independently of which batches the tree walk happens to produce (#730).
// Distinct binary fractions keep this exact even on builds that contract multiplies differently.
static bool showdown_job_order(const GameTree& g) {
  if (g.showdowns.empty()) return false;
  const ShowdownBoard& sb = g.showdowns.front();
  for (int p = 0; p < 2; ++p) {
    const int hp = g.num_hands(p), ho = g.num_hands(1 - p);
    std::vector<float> reach(8 * ho), fold(8 * ho), out(8 * hp), mass(8 * hp), value(hp), compat(hp);
    for (int i = 0; i < 8 * ho; ++i) {
      reach[i] = (i * 7 % 31) / 64.f;
      fold[i] = (i * 3 % 23) / 64.f;
    }
    for (int n = 1; n <= 8; ++n) {
      for (int mask = 0; mask < (1 << n); ++mask) {
        SdJob jobs[8];
        std::fill(out.begin(), out.end(), -999.f);
        std::fill(mass.begin(), mass.end(), -999.f);
        for (int t = 0; t < n; ++t) {
          const bool fused = (mask >> t) & 1;
          jobs[t] = {reach.data() + t * ho, 24.f + t, -12.f - t, 2.f, out.data() + t * hp,
                     !fused && t != n / 2 ? mass.data() + t * hp : nullptr,
                     fused ? fold.data() + t * ho : nullptr, 7.f + t};
        }
        showdown_batch(sb, p, n, jobs, ho);
        for (int t = 0; t < n; ++t) {
          const SdJob& j = jobs[t];
          const SdFold f{j.xf, j.pay};
          std::fill(value.begin(), value.end(), 0.f);
          std::fill(compat.begin(), compat.end(), 0.f);
          showdown_board_scalar(sb, j.W, j.L, j.T, p, j.ro, value.data(), j.compat ? compat.data() : nullptr,
                                j.xf ? &f : nullptr);
          if (!std::equal(value.begin(), value.end(), j.out) ||
              (j.compat && !std::equal(compat.begin(), compat.end(), j.compat))) {
            std::printf("[river batch] player %d, %d jobs, fold mask %d, job %d: DIFFER\n", p, n, mask, t);
            return false;
          }
        }
      }
    }
  }
  std::printf("[river batch] every fold order for 1-8 jobs matches scalar for both players\n");
  return true;
}

// #186: the two-phase river walk (river_cfr) must reproduce walk_t exactly: same regrets and
// strategy sums, bit for bit, after many iterations with pruning, fold pairing, the opponent's fused
// fold and all-in tables in play. Forced on here so scalar builds test the walk logic too.
static bool river_batch_matches() {
  GameConfig cfg;
  parse_cards("KhQs7d4c", cfg.board);
  std::string err;
  RangeWeights w;
  if (!parse_range("AA,KK,QQ,JJ,TT,99,77,44,AK,AQ,AJ,KQ,KJ,QJ,JT,T9s,98s,87s,A5s,K5s", w, err)) return false;
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = w[i];
  if (!parse_range("AA,KK,QQ,JJ,TT,88,77,55,AK,AQ,KQ,KT,QJ,QT,JT,J9s,T9s,65s,A4s", w, err)) return false;
  for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[1][i] = w[i];
  cfg.pot[2] = 100;
  cfg.eff_stack = 400;
  cfg.lines.add = {{0, 50, 50, 150, 150}, {0, 0, 50, 150, 400}, {50, 150, 150, 400}, {0, 0, 0, 100, 100}, {0, 100, 400}};
  GameTree g1, g2;
  if (!g1.build(cfg, err) || !g2.build(cfg, err)) { std::printf("build: %s\n", err.c_str()); return false; }
  if (!showdown_job_order(g1)) return false;
  Solver s1(g1), s2(g2);
  s1.river_batch = false;
  s2.river_batch = true;
  for (int t = 1; t <= 60; ++t) {
    s1.iterate(t);
    s2.iterate(t);
  }
  auto same_state = [&] { return same_bytes(g1.regrets, g2.regrets) && same_bytes(g1.strat, g2.strat); };
  const bool same = same_state();
  std::printf("[river batch] two-phase river walk vs walk_t after 60 iterations: %s (%zu floats)\n",
              same ? "identical" : "DIFFER", g1.regrets.size());
  // The exploitability check's river walk (river_evbr) against walk_evbr, on the same strategies.
  const RootStats a = s1.root_stats(), b = s2.root_stats();
  auto identical = [](const RootStats& x, const RootStats& y) {
    return x.ev[0] == y.ev[0] && x.ev[1] == y.ev[1] && x.mes[0] == y.mes[0] && x.mes[1] == y.mes[1] &&
           x.exploitability == y.exploitability;
  };
  const bool same_stats = identical(a, b) && a.exploitability > 0;
  std::printf("[river batch] exploitability check river walk vs walk_evbr: %s (%.9g vs %.9g)\n",
              same_stats ? "identical" : "DIFFER", a.exploitability, b.exploitability);
  for (GameTree* tree : {&g1, &g2}) {
    for (const auto& n : tree->nodes) {
      if (n.kind != ANodeKind::Decision || n.board_len != 4 || n.num_children < 2) continue;
      const int hands = tree->num_hands(n.player);
      float* sums = tree->strat.data() + n.storage;
      std::fill_n(sums, (n.num_children - 1) * hands, 0.f);
      std::fill_n(sums + (n.num_children - 1) * hands, hands, 1.f);
    }
  }
  const auto pure = s1.root_stats();
  const bool same_deviations = identical(pure, s2.root_stats()) && pure.exploitability != a.exploitability;
  std::printf("[river batch] best responses through zero-probability turn actions: %s\n",
              same_deviations ? "identical" : "DIFFER");
  // Force pure river strategies. The opponent walk must preserve each distinct reach
  // until showdown, even when a zero-reach raise precedes the paired call and fold.
  for (GameTree* tree : {&g1, &g2}) {
    for (const auto& n : tree->nodes) {
      if (n.kind != ANodeKind::Decision || n.board_len != 5 || n.num_children < 2) continue;
      const int hands = tree->num_hands(n.player);
      float* regrets = tree->regrets.data() + n.storage;
      std::fill_n(regrets, tree->node_size(n), 0.f);
      std::fill_n(regrets + (n.num_children - 1) * hands, hands, 1.f);
    }
  }
  s1.pruning = s2.pruning = false;  // still walk through the traverser's zero-probability bets
  s1.iterate(61);
  s2.iterate(61);
  const bool same_pure = same_state();
  std::printf("[river batch] zero-reach river actions vs walk_t: %s\n", same_pure ? "identical" : "DIFFER");
  return same && same_stats && same_deviations && same_pure && !g1.regrets.empty();
}

// set_info_freq auto across the average's restart (set_avg_delay). Replays the reports of a real
// 115K-node flop solve (the viewer's fast-preview sketch, target 0.165 chips, delay 32): the restart
// at iteration 33 lifts exploitability from 2.2 to 4.9, just under the previous report's 5.25. A
// trend fitted across that reads as no progress and waited the longest gap (to 49, at 0.82 chips);
// starting afresh reported at 41 (1.23 chips), which is when the preview's first threshold is met.
// Since #603 the first report, far above the target before the restart, goes straight to 41; the trend
// starts afresh there (the next at 51).
static bool auto_report_schedule() {
  AutoReportSchedule s;
  const double target = 0.165;
  const long long reset = 33;
  // far above the target before the restart (#603): the next report comes 8 iterations after it, then a
  // fresh trend; near the target the schedule is as before
  long long a = s.next(10, 29.38, target, reset), b = s.next(a, 4.88, target, reset);
  AutoReportSchedule near;
  long long n = near.next(10, 1.0, target, reset);
  AutoReportSchedule old;   // no restart passed: the trend runs across it
  long long od = old.next(old.next(old.next(old.next(10, 29.38, target, 0), 11.74, target, 0), 5.25, target, 0), 4.88, target, 0);
  // Without set_avg_delay the restart test never fires; a restart before the first report neither.
  AutoReportSchedule n1, n2;
  long long e1 = n1.next(n1.next(40, 2.0, target, 0), 1.0, target, 0);
  long long e2 = n2.next(n2.next(40, 2.0, target, 33), 1.0, target, 33);
  AutoReportSchedule sampled;
  sampled.next(168, 1.958466, 1.5, 33, 169);
  const auto recheck = sampled.next(196, 1.517621, 1.5, 33, 197);
  const auto after_miss = sampled.next(197, 1.516, 1.5, 33, 199);
  AutoReportSchedule skipped;
  const auto next_weighted = skipped.next(65, 1.51, 1.5, 33, 69);
  // #634, J94 SRP on CPU and GPU: 1.887 at 171, 1.502 at 196 (rechecked at 199), 1.536 there; the next
  // report follows the earlier trend (205) rather than t/4 (248), and far above the target t/4 still holds
  AutoReportSchedule rose;
  rose.next(171, 1.887, 1.5, 33, 172);
  const auto rose_check = rose.next(196, 1.502, 1.5, 33, 199);
  const auto after_rise = rose.next(rose_check, 1.536, 1.5, 33, 201);
  AutoReportSchedule far;
  far.next(60, 40.0, 1.5, 33);
  const auto far_rise = far.next(far.next(80, 20.0, 1.5, 33), 21.0, 1.5, 33);  // 120 + t/4
  bool ok = a == 41 && b == 51 && n == 15 && od == 49 && e1 == e2 &&
            recheck == 197 && after_miss > 199 && next_weighted == 69 && rose_check == 199 &&
            after_rise > 199 && after_rise <= 206 && far_rise == 150;
  std::printf("[auto reports] after the average restarts: reports at 10, %lld, %lld (old schedule %lld), near the target %lld: %s\n",
              a, b, od, n, ok ? "ok" : "WRONG");
  return ok;
}

static bool report_after_slow_interval() {
  const double target = 1.5;
  AutoReportSchedule srp;
  srp.next(114, 3.85660049, target, 33);
  const auto follow_up = srp.next(164, 2.69101149, target, 33);
  const auto crossing = srp.next(follow_up, 2.00486589, target, 33);

  AutoReportSchedule turn;
  turn.next(114, 5.03810430, target, 33);
  const auto steady = turn.next(171, 2.50236574, target, 33);
  const bool ok = follow_up == 191 && crossing == 207 && steady == 233;
  std::printf("[auto reports] slow SRP interval: %lld then %lld, steady turn: %lld: %s\n",
              follow_up, crossing, steady, ok ? "ok" : "WRONG");
  return ok;
}

// ZeroAlloc: a tree-sized array is zero, keeps its contents through growth, and on macOS spans whole pages it
// can say the size of (the Apple hybrid binds the tree's rows to the GPU without a copy only then)
static bool zero_alloc_large_arrays() {
  bool ok = true;
  auto check = [&](bool cond, const char* what) {
    if (!cond) {
      std::printf("[zero alloc] %s FAILED\n", what);
      ok = false;
    }
  };
  const size_t n = (size_t(32) << 20) / sizeof(float) + 1000;  // past the 32 MiB a block is mapped from
  ZVec<float> big(n);
  check(big[0] == 0 && big[n / 2] == 0 && big[n - 1] == 0, "zero");
  big[0] = 1, big[n - 1] = 2;
#ifdef __APPLE__
  const size_t page = getpagesize();
  check(uintptr_t(big.data()) % page == 0, "page-aligned");
  check(ZeroAlloc<float>::block_bytes(big.data(), big.capacity()) >= n * sizeof(float), "block bytes");
  ZVec<float> small(1000);
  check(ZeroAlloc<float>::block_bytes(small.data(), small.capacity()) == malloc_size(small.data()), "small block");
#endif
  big.push_back(3);  // grows into a new block
  check(big[0] == 1 && big[n - 1] == 2 && big[n] == 3 && big[n / 2] == 0, "growth");
  ZVec<float>().swap(big);
  check(big.empty(), "freed");
  if (ok) std::puts("[zero alloc] OK");
  return ok;
}

// fp16_sums_fit reads only the pages that may hold data (state_transfer.hpp): the same answers, and a fresh array's
// untouched pages stay untouched (on macOS a read would make them resident).
static bool fp16_fit_untouched_pages() {
  bool ok = true;
  auto check = [&](bool cond, const char* what) {
    if (!cond) {
      std::printf("[fp16 fit] %s FAILED\n", what);
      ok = false;
    }
  };
  const size_t n = (size_t(64) << 20) / sizeof(float);  // mapped from the system (ZeroAlloc's large blocks)
  ZVec<float> sums(n);
  check(fp16_sums_fit(sums.data(), n), "zeros fit");
#ifdef __APPLE__
  size_t page = 0;
  auto with_data = [&] {
    const std::vector<char> flags = pages_with_data(sums.data(), n * sizeof(float), page);
    return size_t(std::count(flags.begin(), flags.end(), char(1)));
  };
  check(with_data() == 0, "the check leaves a fresh array untouched");
#endif
  sums[n / 2] = 2000.f;
  check(!fp16_sums_fit(sums.data(), n), "a sum past fp16's range found");
#ifdef __APPLE__
  check(with_data() == 1, "one page touched");
#endif
  sums[n / 2] = 1024.f;
  sums[3] = 5.f;
  check(fp16_sums_fit(sums.data(), n), "sums in range fit");
  sums[n - 1] = -1.f;
  check(!fp16_sums_fit(sums.data(), n), "a negative sum found in the last page");
  sums[n - 1] = 0.f;
  sums[n / 3] = std::numeric_limits<float>::quiet_NaN();
  check(!fp16_sums_fit(sums.data(), n), "a NaN found");
  if (ok) std::puts("[fp16 fit] OK");
  return ok;
}

static bool smart_river_spr() {
  ActionTreeParams params;
  params.dead = 100;
  params.eff_stack = 700;
  LineSet lines;
  for (int bet : {25, 75, 150, 300, 700}) lines.add.push_back({0, 0, 0, 0, bet});
  for (int bet : {350, 475, 600, 700}) lines.add.push_back({0, 0, 300, 300, bet});
  std::string err;
  auto root = build_action_tree(params, lines, err);
  if (!root || !simplify_rivers(*root, params.eff_stack, RiverSizing::Smart)) return false;
  std::vector<ActionNode*> nodes;
  index_action_tree(root.get(), nodes);
  auto bets = [&](const std::vector<int32_t>& line) {
    std::vector<int> out;
    for (auto n : nodes)
      if (n->kind == ANodeKind::Decision && n->line == line)
        for (auto a : n->actions)
          if (a.kind == ActKind::Bet) out.push_back(a.total);
    return out;
  };
  if (bets({0, 0, 0, 0}) != std::vector<int>({700, 150, 25}) ||
      bets({0, 0, 300, 300}) != std::vector<int>({700}) || bets({0, 0}) != std::vector<int>({300})) return false;
  lines.add.push_back({0, 0, 0, 0, 75, 300, 700});
  root = build_action_tree(params, lines, err);
  if (!root || !simplify_rivers(*root, params.eff_stack, RiverSizing::Single)) return false;
  index_action_tree(root.get(), nodes);
  return bets({0, 0, 0, 0}) == std::vector<int>({75}) && bets({0, 0, 0, 0, 75}) == std::vector<int>({300}) &&
         bets({0, 0, 0, 0, 75, 300}).empty() && bets({0, 0}) == std::vector<int>({300});
}

int main(int argc, char** argv) {
  init_cards();
  bool big = argc > 1 && std::string(argv[1]) == "big";
  int fails = 0;
  fails += !bfloat_regret_reports();
  if (!equity_prior_startup()) {
    std::puts("[equity prior] FAILED");
    ++fails;
  }
  fails += !sampled_averaging_election();
  fails += !late_pairs_end();
  if (!sums_above_river()) {
    std::puts("[sums above the river] FAILED");
    ++fails;
  }
  fails += !low_reach_average_strategy();
  fails += !parallel_equivalence();
  fails += !auto_report_schedule();
  fails += !report_after_slow_interval();
  fails += !smart_river_spr();
  fails += !zero_alloc_large_arrays();
  fails += !fp16_fit_untouched_pages();
  // #71 convergence experiments still converge: predictive regret matching (PCFR+-style,
  // matching input R + last instantaneous regret) and a delayed strategy average.
  {
    auto pcfr = [&](bool predictive, int delay) {
      GameConfig cfg;
      parse_cards("KhQs7d4c2s", cfg.board);
      std::string err;
      RangeWeights w;
      if (!parse_range("AA,KK,QQ,77,44,22,AK,AQ,KQ,QJs,JTs,T9s,98s,65s,A5s", w, err)) return false;
      for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[0][i] = w[i];
      if (!parse_range("AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s", w, err)) return false;
      for (int i = 0; i < NUM_COMBOS; ++i) cfg.range[1][i] = w[i];
      cfg.pot[2] = 100;
      cfg.eff_stack = 200;
      cfg.lines.add = {{75, 200}, {0, 75, 200}, {0, 50}, {75}};
      GameTree g;
      if (!g.build(cfg, err)) return false;
      if (predictive) g.preds.resize(g.storage_floats);  // what set_predictive allocates
      Solver s(g);
      s.predictive = predictive;
      s.avg_delay = delay;
      for (int t = 1; t <= 300; ++t) s.iterate(t);
      return s.root_stats().exploitability < 0.003 * 100;
    };
    bool ok1 = pcfr(true, 0), ok2 = pcfr(false, 25), ok3 = pcfr(true, 25);
    std::printf("  %s\n", ok1 && ok2 && ok3 ? "ok: predictive / avg_delay converge" : "FAILED: pcfr knobs");
    fails += !(ok1 && ok2 && ok3);
  }
  // River: polar spot, 1 bet size + all-in.
  fails += !run("river", "KhQs7d4c2s", "AA,KK,QQ,77,44,22,AK,AQ,KQ,QJs,JTs,T9s,98s,65s,A5s", "AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s", 100,
                200, {{75, 200}, {0, 75, 200}, {0, 50}, {75}}, 500, 0.003);
  // Turn tree
  fails += !run("turn", "KhQs7d4c", "AA,KK,QQ,77,44,AK,AQ,KQ,QJs,JTs,T9s,98s,A5s,A4s", "AA,KK,QQ,JJ,TT,AK,AQ,KQ,KJ,QJ,JT,T9s,99,88", 100,
                300, {{66, 66, 66 + 132}, {66, 300}, {0, 66, 300}, {0, 0, 66}, {0, 0, 0, 66}}, 300, 0.005);
  // Flop tree, monotone board exercises isomorphism.
  fails += !run("flop-mono", "Kh9h4h", "AA,KK,QQ,JJ,TT,99,AK,AQ,AJ,KQ,KJ,QJ,JT,T9", "AA,KK,QQ,JJ,TT,99,88,AK,AQ,KQ,QJ,JT", 60, 200,
                {{20, 20, 60, 60, 200}, {0, 20, 20, 60, 60}, {0, 0, 40}, {20, 200}}, 200, 0.01);
  fails += !run("flop-mono-noiso", "Kh9h4h", "AA,KK,QQ,JJ,TT,99,AK,AQ,AJ,KQ,KJ,QJ,JT,T9", "AA,KK,QQ,JJ,TT,99,88,AK,AQ,KQ,QJ,JT", 60, 200,
                {{20, 20, 60, 60, 200}, {0, 20, 20, 60, 60}, {0, 0, 40}, {20, 200}}, 200, 0.01, false);
  fails += !run_pruning();
  fails += !pruning_ignores_blocked_hands();
  fails += !mem_accounting();
  fails += !showdown_kernels_match();
  fails += !decompress_midsolve();
  fails += !stochastic_sums();
  fails += !allin_tables_match();
  fails += !gpu_postflop_allin_table_matches();
  fails += !flop_deal_adds_up();
  fails += !flop_subset_one_weight();
  fails += !reach_digits_sums();
  fails += !preflop_runout_tables();
  fails += !river_batch_matches();
  fails += !checkdowns_collapse();
  fails += !one_action_rows();
  fails += !compact_rows_roundtrip();
  if (big) {
    fails += !run("flop-wide", "Qs8d7s",
                  "22+,A2s+,K2s+,Q4s+,J6s+,T6s+,96s+,85s+,75s+,64s+,54s,A2o+,K8o+,Q9o+,J9o+,T9o",
                  "22+,A2s+,K5s+,Q8s+,J8s+,T7s+,97s+,86s+,76s,65s,A8o+,KTo+,QTo+,JTo", 60, 940,
                  {{0, 20, 20, 60, 60, 160}, {20, 60, 60, 160, 160, 940}, {0, 40, 40, 120, 120, 940}, {0, 0, 40, 40, 120}, {20, 20, 20, 60}},
                  100, 0.02);
  }
  std::printf(fails ? "FAILED (%d)\n" : "ALL PASSED\n", fails);
  return fails ? 1 : 0;
}
