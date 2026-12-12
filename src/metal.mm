#include "metal.hpp"
#include "gpu.hpp"
#include "bfloat_regrets.hpp"
#include "fp16_sums.hpp"
#include "state_transfer.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <malloc/malloc.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <mutex>
#include <vector>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include "solver.hpp"
#include "parallel.hpp"
namespace pio {
namespace {
using std::array;
using std::vector;
#include "metal_layout.h"
const char kernel_source[] =
#include "metal_kernels.inc"
    ;

struct Metal {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [dev newCommandQueue];
  id<MTLLibrary> library, compact_library[2][2][2];
  std::once_flag compact_once[2][2][2];
  // sums_as_regrets: a report pass of a hybrid's fp16 sums (#589), which reads them in the regrets' place
  id<MTLLibrary> compile(bool compact, bool half_sums = false, bool sums_as_regrets = false) {
    NSError* error = nil;
    auto options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
#if __MAC_OS_X_VERSION_MIN_REQUIRED < 150000
    else
      options.fastMathEnabled = NO;
#endif
#else
    options.fastMathEnabled = NO;
#endif
    if (compact || half_sums || sums_as_regrets)
      options.preprocessorMacros = @{@"WSOLVER_BFLOAT": @(compact), @"WSOLVER_FP16_SUMS": @(half_sums),
                                     @"WSOLVER_SUMS_AS_REGRETS": @(sums_as_regrets)};
    auto result = [dev newLibraryWithSource:[NSString stringWithUTF8String:kernel_source] options:options error:&error];
    if (!result) fail(error);
    return result;
  }
  Metal() {
    if (!queue) throw std::runtime_error("Metal command queue unavailable");
    library = compile(false);
  }
  [[noreturn]] static void fail(NSError* error) {
    throw std::runtime_error(error ? error.localizedDescription.UTF8String : "Metal command failed");
  }
  id<MTLComputePipelineState> pipeline(NSString* name, bool replay = false, bool early = false,
                                       AverageMode average_mode = DenseAverage, bool compact = false, bool half_sums = false,
                                       unsigned pass_mode = 0, bool sums_as_regrets = false) {
    auto selected_library = library;
    if (compact || half_sums || sums_as_regrets) {
      auto& cached = compact_library[compact][half_sums][sums_as_regrets];
      std::call_once(compact_once[compact][half_sums][sums_as_regrets],
                     [&] { cached = compile(compact, half_sums, sums_as_regrets); });
      selected_library = cached;
    }
    NSError* error = nil;
    auto descriptor = [MTLComputePipelineDescriptor new];
    descriptor.label = name;
    if (replay) {
      auto constants = [MTLFunctionConstantValues new];
      [constants setConstantValue:&early type:MTLDataTypeBool atIndex:0];
      [constants setConstantValue:&average_mode type:MTLDataTypeUInt atIndex:1];
      [constants setConstantValue:&pass_mode type:MTLDataTypeUInt atIndex:2];
      descriptor.computeFunction = [selected_library newFunctionWithName:name constantValues:constants error:&error];
      if (!descriptor.computeFunction) fail(error);
    } else
      descriptor.computeFunction = [selected_library newFunctionWithName:name];
    descriptor.supportIndirectCommandBuffers = replay;
    auto state = [dev newComputePipelineStateWithDescriptor:descriptor
                                                    options:MTLPipelineOptionNone
                                                 reflection:nil
                                                      error:&error];
    if (!state) fail(error);
    if (state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < 128)
      throw std::runtime_error("unsupported Metal threadgroup size");
    return state;
  }
  id<MTLBuffer> buffer(size_t bytes) {
    if (bytes > dev.maxBufferLength) throw std::bad_alloc();
    auto buffer = [dev newBufferWithLength:std::max(bytes, size_t(1)) options:MTLResourceStorageModeShared];
    if (!buffer) throw std::bad_alloc();
    return buffer;
  }
  id<MTLCommandBuffer> command(id<MTLCommandQueue> owner = nil) {
    auto cmd = [(owner ?: queue) commandBuffer];
    if (!cmd) throw std::bad_alloc();
    return cmd;
  }
  id<MTLComputeCommandEncoder> encoder(id<MTLCommandBuffer> cmd) {
    auto enc = [cmd computeCommandEncoder];
    if (!enc) throw std::bad_alloc();
    return enc;
  }
  void wait(id<MTLCommandBuffer> cmd) {
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
      NSError* error = cmd.error;
      if ([error.domain isEqualToString:MTLCommandBufferErrorDomain] && error.code == MTLCommandBufferErrorOutOfMemory)
        throw std::bad_alloc();
      fail(error);
    }
  }
  void finish(id<MTLCommandBuffer> cmd) {
    [cmd commit];
    wait(cmd);
  }
};
// WSOLVER_GPU_PROFILE=1 (as gpu_backend.hpp's for OpenCL and CUDA): each command of the plan replayed in a
// command buffer of its own and timed on the GPU, summed by kernel and level, on stderr at exit. Waiting after
// every command makes the solve slower: only the shares mean anything, not the total.
struct MetalProfile {
  bool on = std::getenv("WSOLVER_GPU_PROFILE") != nullptr;
  std::map<std::string, std::pair<double, long>> spent;  // GPU seconds, calls
  ~MetalProfile() {
    double total = 0;
    for (const auto& entry : spent) total += entry.second.first;
    for (const auto& [what, sn] : spent)
      std::fprintf(stderr, "GPU profile: %-34s %9.1f ms %5.1f%% %6ld calls\n", what.c_str(), sn.first * 1e3,
                   100 * sn.first / std::max(total, 1e-12), sn.second);
  }
};
MetalProfile& metal_profile() {
  static MetalProfile p;
  return p;
}
Metal& metal() {
  static Metal result;
  return result;
}
// The kernels index in 32 bits: the most a record's offset may reach. For tests (#636):
// WSOLVER_METAL_INDEX_LIMIT=<floats> puts it lower, so a small tree meets the checks a large one does.
uint64_t index_limit() {
  static const uint64_t limit = [] {
    const char* v = std::getenv("WSOLVER_METAL_INDEX_LIMIT");
    const unsigned long long x = v ? std::strtoull(v, nullptr, 10) : 0;
    return x > 0 && x < UINT32_MAX ? uint64_t(x) : uint64_t(UINT32_MAX);
  }();
  return limit;
}
// The bytes of [p, p + bytes) on pages not resident now: what touching them adds to the footprint (a fresh mapping's
// untouched zeros, which free memory still counts, and pages the system compressed, which take a page again). Resident
// pages are outside the memory free now: counting them again refused every device made over a tree solved before (a
// `go` after a stop, a share timed and rebuilt), and that solve went on the CPU alone. All of them where mincore
// cannot say.
uint64_t untouched_bytes(const void* p, size_t bytes) {
  if (!p || !bytes) return 0;
  const uintptr_t page = uintptr_t(getpagesize());
  const uintptr_t lo = uintptr_t(p) / page * page, hi = (uintptr_t(p) + bytes + page - 1) / page * page;
  std::vector<char> in((hi - lo) / page);
  if (mincore(reinterpret_cast<caddr_t>(lo), hi - lo, in.data()) != 0) return bytes;
  uint64_t out = 0;
  for (char c : in) out += (c & MINCORE_INCORE) ? 0 : page;
  return std::min<uint64_t>(out, bytes);
}
struct MetalRows {
  unsigned slot = 0;
  bool copied = false;
  ZVec<float> staging;
  id<MTLBuffer> input, output;

  static id<MTLBuffer> shared(Metal& metal, ZVec<float>& rows) {
    const size_t page = getpagesize();
    const size_t bytes = (rows.size() * sizeof(float) + page - 1) & ~(page - 1);
    if (!bytes || uintptr_t(rows.data()) % page || bytes > metal.dev.maxBufferLength ||
        ZeroAlloc<float>::block_bytes(rows.data(), rows.capacity()) < bytes)
      return nil;
    return [metal.dev newBufferWithBytesNoCopy:rows.data()
                                        length:bytes
                                       options:MTLResourceStorageModeShared
                                   deallocator:nil];
  }

  void bind(Metal& metal, ZVec<float>& current, bool staged) {
    input = staged ? nil : shared(metal, current);
    if (input) {
      staging.resize(current.size());
      output = shared(metal, staging);
      if (output) return;
      ZVec<float>().swap(staging);
    }
    input = output = metal.buffer(current.size() * sizeof(float));
  }

  void prepare(const ZVec<float>& current, bool refresh) {
    if (input == output && (!copied || refresh) && !current.empty()) {
      memcpy(input.contents, current.data(), current.size() * sizeof(float));
      copied = true;
    }
  }

  void publish(ZVec<float>& current) {
    if (input != output) {
      current.swap(staging);
      std::swap(input, output);
      slot ^= 1;
    } else if (!current.empty()) {
      memcpy(current.data(), output.contents, current.size() * sizeof(float));
    }
  }
};

// On a tight float32 resume the strategy buffer is both input and output.
// Store the exact nonzero words before a write, so even a failure between
// player passes leaves the last committed iteration available to the CPU.
struct SumCheckpoint {
  id<MTLComputePipelineState> pipeline;
  id<MTLBuffer> masks, offsets, literals, used;
  uint32_t count = 0, capacity = 0;

  static size_t groups(size_t words) { return (words + 1023) / 1024; }
  static size_t directory_bytes(size_t words) { return (33 * groups(words) + 1) * sizeof(uint32_t); }

  void allocate(Metal& m, size_t words, size_t budget) {
    count = uint32_t(words);
    capacity = uint32_t((budget - directory_bytes(words)) / sizeof(uint32_t));
    pipeline = m.pipeline(@"checkpoint_sums");
    masks = m.buffer(32 * groups(words) * sizeof(uint32_t));
    offsets = m.buffer(groups(words) * sizeof(uint32_t));
    literals = m.buffer(size_t(capacity) * sizeof(uint32_t));
    used = m.buffer(sizeof(uint32_t));
  }

  void capture(Metal& m, id<MTLCommandQueue> queue, id<MTLBuffer> source) {
    *static_cast<uint32_t*>(used.contents) = 0;
    auto cmd = m.command(queue);
    auto enc = m.encoder(cmd);
    [enc setComputePipelineState:pipeline];
    id<MTLBuffer> buffers[] = {source, masks, offsets, literals, used};
    for (unsigned i = 0; i < 5; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    const uint32_t limits[] = {count, capacity};
    [enc setBytes:limits length:sizeof(limits) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(groups(count), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    m.finish(cmd);
    if (*static_cast<uint32_t*>(used.contents) > capacity) throw std::bad_alloc();
  }

  void restore(float* sums) const {
    const auto* bits = static_cast<const uint32_t*>(masks.contents);
    const auto* positions = static_cast<const uint32_t*>(offsets.contents);
    const auto* words = static_cast<const uint32_t*>(literals.contents);
    std::fill_n(sums, count, 0.0f);
    for (size_t g = 0; g < groups(count); ++g) {
      uint32_t pos = positions[g];
      for (unsigned k = 0; k < 32; ++k)
        for (uint32_t mask = bits[g * 32 + k]; mask; mask &= mask - 1)
          sums[g * 1024 + k * 32 + std::countr_zero(mask)] = std::bit_cast<float>(words[pos++]);
    }
  }
};

struct BoardTables {
  vector<BoardPrefixes> boards;
  vector<PrefixEntry> indices;
  vector<HandPrefixes> heroes;
  BoardTables(const GameTree& g, const ShowdownBoard& fold, int p) {
    const unsigned H = g.num_hands(p);
    boards.resize(g.showdowns.size() + 1);
    auto board_at = [&](size_t i) -> const ShowdownBoard& { return i < g.showdowns.size() ? g.showdowns[i] : fold; };
    unsigned total = 0;
    for (size_t i = 0; i < boards.size(); ++i) {
      boards[i].index_offset = total;
      boards[i].hand_offset = i * H;
      total += 53 + 3 * board_at(i).ent[1 - p].size();
    }
    indices.resize(total);
    HandPrefixes blocked{};
    blocked.same = -1;
    heroes.resize(boards.size() * H, blocked);
    pool().parallel_for(int(boards.size()), [&](int index) {
      auto& b = boards[index];
      const auto& sd = board_at(index);
      const auto& opponents = sd.ent[1 - p];
      unsigned count[53]{}, position[53];
      count[0] = opponents.size();
      for (const auto& o : opponents) {
        ++count[1 + o.c1];
        ++count[1 + o.c2];
      }
      for (int c = 0; c < 53; ++c) {
        position[c] = b.start[c];
        b.start[c + 1] = b.start[c] + 1 + count[c];
      }
      auto* entries = indices.data() + b.index_offset;
      vector<uint16_t> slots(b.start[53]);
      unsigned hero_start = 0, opp_start = 0;
      for (auto [hero_end, opp_end] : sd.groups[p]) {
        for (unsigned j = hero_start; j < hero_end; ++j) {
          auto h = sd.ent[p][j];
          auto& m = heroes[b.hand_offset + h.idx];
          m.same = h.same;
          m.live = 1;
          unsigned c[3] = {0, 1u + h.c1, 1u + h.c2};
          for (int k = 0; k < 3; ++k) {
            m.lo[k] = position[c[k]];
            slots[m.lo[k]] = 1;
          }
        }
        for (unsigned j = opp_start; j < opp_end; ++j) {
          auto o = opponents[j];
          entries[++position[0]].hand = o.idx;
          entries[++position[1 + o.c1]].hand = o.idx;
          entries[++position[1 + o.c2]].hand = o.idx;
        }
        for (unsigned j = hero_start; j < hero_end; ++j) {
          auto h = sd.ent[p][j];
          auto& m = heroes[b.hand_offset + h.idx];
          m.hi[0] = position[0];
          m.hi[1] = position[1 + h.c1];
          m.hi[2] = position[1 + h.c2];
          for (auto j : m.hi) slots[j] = 1;
        }
        hero_start = hero_end;
        opp_start = opp_end;
      }
      b.prefix_count = first_rank_prefix;
      for (unsigned c = 0; c < 53; ++c) {
        const unsigned first = b.start[c], last = b.start[c + 1] - 1;
        slots[first] = empty_prefix;
        if (first == last) continue;
        slots[last] = total_prefix + c;
        entries[last].slot = slots[last];
        for (unsigned j = first + 1; j < last; ++j) {
          if (slots[j]) {
            slots[j] = b.prefix_count++;
            entries[j].slot = slots[j];
          }
        }
      }
      for (const auto& h : sd.ent[p]) {
        auto& m = heroes[b.hand_offset + h.idx];
        for (int c = 0; c < 3; ++c) {
          m.lo[c] = slots[m.lo[c]];
          m.hi[c] = slots[m.hi[c]];
        }
      }
    });
  }
};
class PostflopSolve final : public MetalSolve {
 public:
  Metal& m = metal();
  id<MTLComputePipelineState> propagate_reach, update_values, terminals, river_pairs, river_rounds,
      allins, wide_rounds, bet_checks, two_bets, wide_two_bets, lead_checks, wide_lead_checks;
  id<MTLBuffer> nodes, node_ids, r[2], v, cards, iso, perms[2], boards[2], indices[2], heroes[2], rounds;
  id<MTLBuffer> equity[2], equity_tables, allin_batches, bet_check_nodes, two_bet_nodes, lead_check_nodes;
  // A queue can retain the previous solve's workspace beyond its last command.
  id<MTLCommandQueue> queue;
  MetalRows regrets, strategy_sums;
  SumCheckpoint checkpoint;
  bool compact_regrets = false, regrets_current_on_cpu = true;
  bool compact_sums = false, sums_current_on_cpu = true;
  void publish_sums(GameTree& g) {
    if (sums_current_on_cpu) return;
    const auto* source = static_cast<const uint16_t*>(strategy_sums.input.contents);
    transfer_state(source, g.strat.data(), g.strat.size(), [](uint16_t word) { return fp16_sum_value(word); });
    sums_current_on_cpu = true;
  }

  void publish_regrets(GameTree& g) {
    if (regrets_current_on_cpu) return;
    const auto* source = static_cast<const uint16_t*>(regrets.input.contents);
    transfer_state(source, g.regrets.data(), g.regrets.size(),
                   [](uint16_t word) { return std::bit_cast<float>(bfloat_regret_bits(word)); });
    regrets_current_on_cpu = true;
  }

  void publish_for_cpu(GameTree& g) override {
    publish_sums(g);
    publish_regrets(g);
  }

  void finish_for_cpu(GameTree& g) override {
    replays = {};
    regrets.output = nil;
    strategy_sums.output = nil;
    r[0] = r[1] = v = nil;
    publish_sums(g);
    strategy_sums.input = nil;
    publish_regrets(g);
  }

  void prepare_regrets(const GameTree& g) {
    auto* dest = static_cast<uint16_t*>(regrets.input.contents);
    transfer_state(g.regrets.data(), dest, g.regrets.size(),
                   [](float value) { return bfloat_regret_word(std::bit_cast<uint32_t>(value)); });
  }
  struct Range {
    size_t start, count;
  };
  vector<Range> levels;
  vector<array<Range, 2>> reach_levels;
  Range terminal_range, pair_range, round_range, bet_check_range, two_bet_range, lead_check_range, allin_range;
  size_t stride, state_bytes, round_bytes[2]{};
  uint64_t workspace_peak = 0;
  bool stage_regrets = false, stage_sums = false;
  int prepared_iteration = 0;
  struct Replay {
    id<MTLIndirectCommandBuffer> commands;
    NSUInteger count = 0;
    vector<std::string> labels;  // each command's kernel and level, for WSOLVER_GPU_PROFILE
  };
  struct {
    Replay plans[3][2][2][2][2];  // average mode, regret slot, strategy slot, updating player, refreshed reach
  } replays;
  bool write_sums = true;
  bool early_replay = false;
  NSMutableDictionary<NSString*,id<MTLComputePipelineState>>* specialized_pipelines[8][2][3][3]{};  // + pass mode
  id<MTLBuffer> params[2];
  template <class V>
  id<MTLBuffer> copy_buffer(const V& x) {
    auto n = x.size() * sizeof(x[0]);
    auto b = m.buffer(std::max(size_t(16), n));
    if (n) memcpy(b.contents, x.data(), n);
    return b;
  }
  void check_workspace(GameTree& g, bool allow_checkpoint, uint64_t available, uint64_t value_rows, uint64_t reach_floats,
                       uint64_t mappings, uint64_t round_storage, uint64_t batches, uint64_t equity_bytes) {
    const size_t N = g.nodes.size();
    uint64_t hands = g.num_hands(0) + g.num_hands(1);
    uint64_t boardBytes =
        (g.showdowns.size() + 1) *
        (2 * sizeof(BoardPrefixes) + hands * (sizeof(HandPrefixes) + 3 * sizeof(PrefixEntry)) +
         106 * sizeof(PrefixEntry));
    uint64_t workspace = (value_rows * stride + reach_floats) * sizeof(float) + 2 * state_bytes;
    uint64_t peak = workspace + equity_bytes +
                    2 * (boardBytes + N * (sizeof(TraversalNode) + 4 * sizeof(unsigned)) +
                         mappings * 2 * sizeof(unsigned) + round_storage + batches * sizeof(AllinBatch)) +
                    128 * stride;
    if (mappings > UINT32_MAX || (g.showdowns.size() + 1) * (3 * stride + 53) > UINT32_MAX)
      throw std::runtime_error("tree exceeds Metal board index limits");
    const uint64_t limit = m.dev.recommendedMaxWorkingSetSize;
    workspace_peak = peak;
    if (peak > available || peak > limit) {
      // Sharing published sums removes one allocation but still binds it on
      // the GPU. Respect both the free-memory and device working-set limits.
      const uint64_t reduced = peak - state_bytes;
      if (!allow_checkpoint || !state_bytes || !g.iterations || available <= reduced || limit <= peak)
        throw std::runtime_error("Metal workspace exceeds available memory");
      const uint64_t budget = std::min(available - reduced, limit - peak);
      if (budget < SumCheckpoint::directory_bytes(g.storage_floats) + sizeof(uint32_t))
        throw std::runtime_error("Metal workspace exceeds available memory");
      strategy_sums.input = strategy_sums.output = MetalRows::shared(m, g.strat);
      if (!strategy_sums.input) throw std::runtime_error("Metal cannot share the published strategy storage");
      checkpoint.allocate(m, g.strat.size(), budget);
      stage_regrets = peak + budget + state_bytes > limit;
      return;
    }
    // Zero-copy rows also bind the published CPU arrays for the duration of each command.
    stage_sums = peak + 2 * state_bytes > limit;
    stage_regrets = peak + state_bytes > limit;
  }
  // roots: the whole tree, or a hybrid solve's turn subtrees (MetalSubtrees, #589), whose rows are the tree's
  // own: bound in place by their owner, so no state is allocated or counted here.
  explicit PostflopSolve(GameTree& g, uint64_t available, const vector<std::pair<unsigned, unsigned>>* roots = nullptr,
                         bool allow_checkpoint = false) {
    queue = roots ? m.queue : [m.dev newCommandQueue];
    if (!queue) throw std::bad_alloc();
    stride = (std::max(g.num_hands(0), g.num_hands(1)) + 31) & ~size_t(31);
    state_bytes = roots ? 0 : g.storage_floats * sizeof(float);
    const size_t pairs = size_t(g.num_hands(0)) * g.num_hands(1);
    // The records' fields are 32-bit: node ids (twice over in the level lists), the equity tables, and the whole
    // tree's rows. The value rows and reaches are checked as packed (pack_nodes), and a hybrid's rows by its owner
    // (MetalSubtrees): what the device holds, not the tree (#636), whose nodes x stride once stood for both.
    if (!g.num_hands(0) || !g.num_hands(1) || 2 * uint64_t(g.nodes.size()) + 1 > UINT32_MAX ||
        (!roots && g.storage_floats > index_limit()) || pairs * g.allins.size() > UINT32_MAX)
      throw std::runtime_error("tree exceeds Metal index limits");
    if (2 * g.nodes.size() * sizeof(TraversalNode) > available)
      throw std::runtime_error("Metal workspace exceeds available memory");
    vector<AllinTable> tables;
    size_t table_words = 0;
    for (const auto& ar : g.allins) {
      const unsigned width = ar.e2b.empty() ? sizeof(int16_t) : sizeof(int8_t);
      tables.push_back({unsigned(table_words), width, .5f * ar.scale});
      table_words += (pairs * width + 1) / 2;
    }
    const size_t equity_bytes = 2 * table_words * sizeof(int16_t) + tables.size() * sizeof(AllinTable);
    pack_hands(g);  // first: its boards' prefix slots size the fused river passes (pack_nodes)
    pack_nodes(g, allow_checkpoint, available, equity_bytes, roots);
    if (!levels.empty()) {
      propagate_reach = m.pipeline(@"propagate_reach", true);
      update_values = m.pipeline(@"update_values", true);
    }
    if (terminal_range.count) terminals = m.pipeline(@"terminal", true);
    if (pair_range.count) river_pairs = m.pipeline(@"river_call_fold", true);
    if (allin_range.count) allins = m.pipeline(@"allin", true);
    if (bet_check_range.count) bet_checks = m.pipeline(@"river_bet_check", true);
    if (two_bet_range.count) {
      if (4 * std::min(round_bytes[0], round_bytes[1]) <= m.dev.maxThreadgroupMemoryLength)
        two_bets = m.pipeline(@"river_two_bets", true);
      if (4 * std::max(round_bytes[0], round_bytes[1]) > m.dev.maxThreadgroupMemoryLength)
        wide_two_bets = m.pipeline(@"river_two_bets_wide", true);
    }
    if (lead_check_range.count) {
      if (3 * std::min(round_bytes[0], round_bytes[1]) <= m.dev.maxThreadgroupMemoryLength)
        lead_checks = m.pipeline(@"river_lead_check", true);
      if (3 * std::max(round_bytes[0], round_bytes[1]) > m.dev.maxThreadgroupMemoryLength)
        wide_lead_checks = m.pipeline(@"river_lead_check_wide", true);
    }
    if (round_range.count) {
      const auto limit = m.dev.maxThreadgroupMemoryLength;
      if (3 * std::min(round_bytes[0], round_bytes[1]) <= limit)
        river_rounds = m.pipeline(@"river_betting_round", true);
      if (3 * std::max(round_bytes[0], round_bytes[1]) > limit)
        wide_rounds = m.pipeline(@"river_betting_round_wide", true);
    }

    pack_allins(g, tables, table_words);
    for (auto& b : params) b = m.buffer(sizeof(IterationParams));
  }

  void pack_hands(const GameTree& g) {
    vector<array<uint8_t, 2>> hand_cards(2 * stride, {255, 255});
    ShowdownBoard fold;
    for (int p = 0; p < 2; ++p) {
      for (int h = 0; h < g.num_hands(p); ++h) {
        hand_cards[p * stride + h] = {g.hcard[p][0][h], g.hcard[p][1][h]};
        fold.ent[p].push_back(
            {uint16_t(h), hand_cards[p * stride + h][0], hand_cards[p * stride + h][1], int16_t(g.same_hand[p][h])});
      }
      vector<uint16_t> permutations(24 * stride);
      for (uint8_t j = 0; j < 24; ++j)
        if (g.perm_hand[p][j].size())
          std::copy(g.perm_hand[p][j].begin(), g.perm_hand[p][j].end(), permutations.begin() + j * stride);
      perms[p] = copy_buffer(permutations);
    }
    cards = copy_buffer(hand_cards);
    for (int p = 0; p < 2; ++p) {
      fold.groups[p].push_back({uint16_t(g.num_hands(p)), uint16_t(g.num_hands(1 - p))});
      BoardTables b(g, fold, p);
      size_t prefixes = 0;
      for (size_t i = 0; i < g.showdowns.size(); ++i)
        prefixes = std::max(prefixes, size_t(b.boards[i].prefix_count));
      round_bytes[p] = (prefixes + g.num_hands(1 - p)) * sizeof(float);
      boards[p] = copy_buffer(b.boards);
      indices[p] = copy_buffer(b.indices);
      heroes[p] = copy_buffer(b.heroes);
    }
  }

  template <typename Count, typename Outcomes>
  static void pack_counts(const GameTree& g, uint64_t board, const Outcomes& outcomes, Count* oop, Count* ip) {
    const int H = g.num_hands(0), O = g.num_hands(1);
    for (int h = 0; h < H; ++h) {
      const uint64_t hero = combo_mask(g.hands[0][h]);
      for (int o = 0; o < O; ++o) {
        const uint64_t opp = combo_mask(g.hands[1][o]);
        const size_t pair = size_t(h) * O + o;
        const Count count = (hero & opp) || ((hero | opp) & board) ? -1 : outcomes[pair];
        oop[pair] = count;
        ip[size_t(o) * H + h] = count;
      }
    }
  }

  void pack_allins(const GameTree& g, const vector<AllinTable>& tables, size_t table_words) {
    equity_tables = copy_buffer(tables);
    for (auto& buffer : equity) buffer = m.buffer(table_words * sizeof(int16_t));
    pool().parallel_for(int(g.allins.size()), [&](int k) {
      const auto& ar = g.allins[k];
      auto* oop = static_cast<int16_t*>(equity[0].contents) + tables[k].word_offset;
      auto* ip = static_cast<int16_t*>(equity[1].contents) + tables[k].word_offset;
      uint64_t board = 0;
      for (auto card : ar.cards) board |= card_bit(card);
      if (ar.e2b.empty()) pack_counts(g, board, ar.e2, oop, ip);
      else pack_counts(g, board, ar.e2b, reinterpret_cast<int8_t*>(oop), reinterpret_cast<int8_t*>(ip));
    });
  }

  template <typename Round>
  static void pack_river_payoff(const GameTree& g, Round& r, unsigned channel, unsigned showdown, bool has_fold) {
    const auto& pay = g.term_pay(g.nodes[showdown]);
    std::copy_n(pay.w, 2, r.win[channel]);
    std::copy_n(pay.l, 2, r.loss[channel]);
    std::copy_n(pay.t, 2, r.tie[channel]);
    if (has_fold) std::copy_n(g.term_pay(g.nodes[showdown + 1]).w, 2, r.fold[channel]);
  }

  static bool read_river_round(const GameTree& g, unsigned i, RiverRound& r) {
    const auto& n = g.nodes[i];
    if (n.kind != ANodeKind::Decision || n.board_len != 5) return false;
    r.root = i;
    auto call_fold = [&](const GNode& node, unsigned actor) {
      return node.kind == ANodeKind::Decision && node.player == actor && node.num_children == 2 &&
             g.nodes[node.first_child].kind == ANodeKind::Showdown &&
             g.nodes[node.first_child + 1].kind == ANodeKind::Fold;
    };
    const bool final_raise = n.num_children == 3;
    if (final_raise || (n.num_children == 2 && g.nodes[n.first_child + 1].kind == ANodeKind::Showdown)) {
      const unsigned last = n.first_child + 1;
      const auto& response = g.nodes[n.first_child];
      if (g.nodes[last].kind != ANodeKind::Showdown || (final_raise && g.nodes[last + 1].kind != ANodeKind::Fold))
        return false;
      r.board = g.nodes[last].aux;
      r.storage[0] = n.storage;
      r.storage[1] = response.storage;
      if (call_fold(response, 1 - n.player)) {
        r.kind = final_raise ? FinalRaise : BetThenCheck;
        pack_river_payoff(g, r, 0, response.first_child, true);
        pack_river_payoff(g, r, 1, last, final_raise);
        return true;
      }
      if (final_raise || response.kind != ANodeKind::Decision || response.player == n.player ||
          response.num_children != 3)
        return false;
      const auto& raised = g.nodes[response.first_child];
      const unsigned called = response.first_child + 1;
      if (!call_fold(raised, n.player) || g.nodes[called].kind != ANodeKind::Showdown ||
          g.nodes[called + 1].kind != ANodeKind::Fold)
        return false;
      r.kind = BetWithRaise;
      r.storage[2] = raised.storage;
      pack_river_payoff(g, r, 0, raised.first_child, true);
      pack_river_payoff(g, r, 1, called, true);
      pack_river_payoff(g, r, 2, last, false);
      return true;
    }
    if (n.num_children != 2) return false;
    auto decision = [&](unsigned index, int actor) {
      const auto& d = g.nodes[index];
      return d.kind == ANodeKind::Decision && d.num_children == 2 && d.player == actor;
    };
    unsigned lead = n.first_child, check = lead + 1;
    if (!decision(lead, 1 - n.player) || !decision(check, 1 - n.player)) return false;
    unsigned bet = g.nodes[check].first_child, last = bet + 1;
    if (!decision(bet, n.player) || g.nodes[last].kind != ANodeKind::Showdown) return false;
    unsigned call0 = g.nodes[lead].first_child, call1 = g.nodes[bet].first_child;
    if (g.nodes[call0].kind != ANodeKind::Showdown || g.nodes[call0 + 1].kind != ANodeKind::Fold ||
        g.nodes[call1].kind != ANodeKind::Showdown || g.nodes[call1 + 1].kind != ANodeKind::Fold)
      return false;
    r.board = g.nodes[last].aux;
    unsigned decisions[] = {i, lead, check, bet};
    for (int j = 0; j < 4; ++j) r.storage[j] = g.nodes[decisions[j]].storage;
    pack_river_payoff(g, r, 0, call0, true);
    pack_river_payoff(g, r, 1, call1, true);
    pack_river_payoff(g, r, 2, last, false);
    r.kind = BetBothSides;
    return true;
  }

  static bool read_paired_river_round(const GameTree& g, unsigned i, PairedRiverRound& pair) {
    const auto& n = g.nodes[i];
    if (n.num_children != 2) return false;
    const unsigned lead = n.first_child, check = lead + 1;
    if (g.nodes[lead].player == n.player || g.nodes[check].player != g.nodes[lead].player) return false;
    pair.root = i;
    return read_river_round(g, lead, pair.branches[0]) && pair.branches[0].kind == FinalRaise &&
           read_river_round(g, check, pair.branches[1]) && pair.branches[1].kind == BetWithRaise;
  }

  static bool pack_two_bet_river(const GameTree& g, unsigned index, vector<TwoBetRiver>& out) {
    const auto& n = g.nodes[index];
    if (n.kind != ANodeKind::Decision || n.board_len != 5 || (n.num_children != 3 && n.num_children != 4))
      return false;
    const unsigned big = n.first_child;
    const bool has_big_bet = n.num_children != 3 || g.nodes[big + 1].kind != ANodeKind::Showdown;
    const unsigned small = has_big_bet ? big + 1 : big, passive = small + 1;
    auto decision = [&](unsigned id, int actor, int count) {
      const auto& node = g.nodes[id];
      return node.kind == ANodeKind::Decision && node.player == actor && node.num_children == count;
    };
    if ((has_big_bet && !decision(big, 1 - n.player, 2)) || !decision(small, 1 - n.player, 3) ||
        g.nodes[passive].kind != ANodeKind::Showdown)
      return false;
    if ((!has_big_bet || n.num_children == 4) && g.nodes[passive + 1].kind != ANodeKind::Fold) return false;
    const unsigned raised = g.nodes[small].first_child;
    if (!decision(raised, n.player, 2)) return false;
    unsigned showdowns[] = {g.nodes[big].first_child, g.nodes[raised].first_child, raised + 1, passive};
    for (unsigned k = has_big_bet ? 0 : 1; k < 3; ++k)
      if (g.nodes[showdowns[k]].kind != ANodeKind::Showdown || g.nodes[showdowns[k] + 1].kind != ANodeKind::Fold)
        return false;
    unsigned decisions[] = {index, big, small, raised};
    TwoBetRiver r{};
    r.root = index;
    r.board = g.nodes[passive].aux;
    for (unsigned k = 0; k < 4; ++k) {
      r.storage[k] = g.nodes[decisions[k]].storage;
      if (k > 0 || has_big_bet) pack_river_payoff(g, r, k, showdowns[k], k < 3 || !has_big_bet || n.num_children == 4);
    }
    r.has_big_bet = has_big_bet;
    out.push_back(r);
    return true;
  }

  static size_t round_channel_bytes(unsigned hands) { return (4 * hands + 53) * sizeof(float); }

  // roots (a hybrid solve, #589, as gpu_pack.hpp's for #582): the turn subtrees at these nodes, each dealt the
  // card beside it; root j's reaches are rows j of each player's reach buffer and its values row j of the values.
  void pack_nodes(GameTree& g, bool allow_checkpoint, uint64_t available, uint64_t equity_bytes,
                  const vector<std::pair<unsigned, unsigned>>* roots = nullptr) {
    const size_t N = g.nodes.size();
    vector<TraversalNode> packed_nodes(N);
    vector<RiverRound> betting_rounds, final_bets;
    vector<PairedRiverRound> lead_check_rounds;
    vector<TwoBetRiver> two_bet_rivers;
    // one channel of a fused river pass: the boards' own prefix slots and the reaches (round_bytes, packed first), as
    // gpu_pack.hpp's; the most a range could take (4 floats a hand) left wide ranges' rounds to the level path
    const size_t packed = std::max(round_bytes[0], round_bytes[1]);
    const size_t channel_bytes = packed ? packed : round_channel_bytes(std::max(g.num_hands(0), g.num_hands(1)));
    const bool rounds_fit = channel_bytes <= m.dev.maxThreadgroupMemoryLength;
    const bool bet_checks_fit = 2 * channel_bytes <= m.dev.maxThreadgroupMemoryLength;
    vector<unsigned> list, frontier{0}, terminal_ids, paired_ids, allin_ids;
    vector<array<unsigned, 2>> deals_by_node;
    std::unordered_map<uint64_t, unsigned> outcomes;
    for (unsigned j = 0; j < g.allins.size(); ++j) {
      uint64_t mask = 0;
      for (auto c : g.allins[j].cards) mask |= card_bit(c);
      outcomes[mask] = j;
    }
    vector<unsigned> showdown(N, UINT32_MAX);
    for (size_t i = N; i-- > 0;) {
      const auto& n = g.nodes[i];
      if (n.kind == ANodeKind::Showdown)
        showdown[i] = i;
      else if (n.num_children == 1 && n.kind == ANodeKind::Decision)
        showdown[i] = showdown[n.first_child];
      else if (n.kind == ANodeKind::Chance && g.chances[n.aux].cards.size() == size_t(52 - n.board_len) &&
               std::all_of(showdown.begin() + n.first_child, showdown.begin() + n.first_child + n.num_children,
                           [](unsigned end) { return end != UINT32_MAX; }))
        showdown[i] = showdown[n.first_child];
    }
    const unsigned reach_stride[] = {unsigned(g.num_hands(0) + 31) & ~31u, unsigned(g.num_hands(1) + 31) & ~31u};
    uint64_t reach_floats[] = {reach_stride[0], reach_stride[1]};  // 64-bit: checked against 32 once counted
    unsigned value_rows = 1;
    if (roots) {
      frontier.clear();
      for (unsigned j = 0; j < roots->size(); ++j) {
        const auto [root, card] = (*roots)[j];
        auto& r = packed_nodes[root];
        r.value_row = j;
        r.card = card;
        r.public_cards = card + 1;  // below a flop root's deal, as Deal gives its children
        for (int p = 0; p < 2; ++p) r.reach_offset[p] = j * reach_stride[p];
        frontier.push_back(root);
      }
      reach_floats[0] = std::max<unsigned>(1, roots->size()) * reach_stride[0];
      reach_floats[1] = std::max<unsigned>(1, roots->size()) * reach_stride[1];
      value_rows = std::max<unsigned>(1, roots->size());
    }
    while (!frontier.empty()) {
      size_t start = list.size();
      vector<unsigned> next;
      for (auto i : frontier) {
        const auto& n = g.nodes[i];
        auto& a = packed_nodes[i];
        a.child = n.first_child;
        a.count = n.num_children;
        a.actor = n.player;
        a.storage = n.storage;
        a.aux = n.aux;
        if (bet_checks_fit && pack_two_bet_river(g, i, two_bet_rivers)) continue;
        if (rounds_fit && n.kind == ANodeKind::Decision && n.board_len == 5) {
          PairedRiverRound pair{};
          if (read_paired_river_round(g, i, pair)) {
            lead_check_rounds.push_back(pair);
            continue;
          }
          RiverRound round{};
          if (read_river_round(g, i, round) && (round.kind != BetThenCheck || bet_checks_fit)) {
            (round.kind == BetThenCheck ? final_bets : betting_rounds).push_back(round);
            continue;
          }
        }
        if (n.kind == ANodeKind::Decision && n.board_len == 5 && n.num_children == 2 &&
            g.nodes[n.first_child].kind == ANodeKind::Showdown && g.nodes[n.first_child + 1].kind == ANodeKind::Fold) {
          paired_ids.push_back(i);
          for (unsigned k = 0; k < 2; ++k) {
            auto& child = packed_nodes[a.child + k];
            const auto& original = g.nodes[a.child + k];
            const auto& pay = g.term_pay(original);
            child.aux = original.aux;
            std::copy_n(pay.w, 2, child.win);
            std::copy_n(pay.l, 2, child.loss);
            std::copy_n(pay.t, 2, child.tie);
          }
          continue;
        }
        if (n.kind == ANodeKind::Chance && showdown[i] != UINT32_MAX) {
          auto found = outcomes.find(g.chances[n.aux].board_mask);
          if (found != outcomes.end()) {
            a.kind = AllIn;
            a.aux = found->second;
            auto pay = g.term_pay(g.nodes[showdown[i]]);
            std::copy_n(pay.w, 2, a.win);
            std::copy_n(pay.l, 2, a.loss);
            allin_ids.push_back(i);
            continue;
          }
        }
        if (n.kind == ANodeKind::Decision || n.kind == ANodeKind::Chance) {
          a.kind = n.kind == ANodeKind::Chance ? Deal : Decision;
          if (a.kind != Decision || a.count > 1) list.push_back(i);
          if (a.kind == Deal) {
            const auto& ci = g.chances[n.aux];
            a.deals = deals_by_node.size();
            a.chance_weight = 1.f / ci.num_possible;
            for (unsigned k = 0; k < a.count; ++k) {
              packed_nodes[a.child + k].card = ci.cards[k];
              deals_by_node.push_back({a.child + k, 0});
              for (auto cp : ci.iso[k]) deals_by_node.push_back({a.child + k, PERM_INV[cp.second]});
            }
            a.deal_count = deals_by_node.size() - a.deals;
          }
          // A decision reads each hand independently, so its first child can reduce into the parent row.
          const bool reuse_first = a.kind == Decision;
          a.child_value = value_rows;
          value_rows += a.count - reuse_first;
          for (unsigned k = 0; k < a.count; ++k) {
            packed_nodes[a.child + k].public_cards =
                a.kind == Deal ? (a.public_cards << 8) | (packed_nodes[a.child + k].card + 1) : a.public_cards;
            packed_nodes[a.child + k].value_row = reuse_first && k == 0 ? a.value_row : a.child_value + k - reuse_first;
            for (int p = 0; p < 2; ++p) {
              auto& offset = packed_nodes[a.child + k].reach_offset[p];
              offset = a.reach_offset[p];
              if (a.kind == Decision && a.actor == unsigned(p) && a.count > 1) {
                offset = unsigned(reach_floats[p]);
                reach_floats[p] += reach_stride[p];
              }
            }
            next.push_back(a.child + k);
          }
        } else {
          auto pay = g.term_pay(n);
          std::copy_n(pay.w, 2, a.win);
          std::copy_n(pay.l, 2, a.loss);
          std::copy_n(pay.t, 2, a.tie);
          if (n.kind == ANodeKind::Fold) {
            a.kind = Fold;
            a.aux = g.showdowns.size();
            terminal_ids.push_back(i);
          } else if (n.board_len == 5) {
            a.kind = RiverShowdown;
            terminal_ids.push_back(i);
          } else {
            a.kind = AllIn;
            allin_ids.push_back(i);
          }
        }
      }
      if (list.size() > start) levels.push_back({start, list.size() - start});
      frontier = std::move(next);
    }
    for (Range level : levels) {
      array<Range, 2> by_player;
      for (unsigned p = 0; p < 2; ++p) {
        size_t start = list.size();
        for (size_t j = level.start; j < level.start + level.count; ++j) {
          unsigned index = list[j];
          const auto& node = packed_nodes[index];
          if (node.kind == Decision && node.actor == p && node.count > 1) list.push_back(2 * index + p);
        }
        by_player[p] = {start, list.size() - start};
      }
      reach_levels.push_back(by_player);
    }
    // The river's work by board, as gpu_pack.hpp does for OpenCL and CUDA (#599): the threadgroups running at
    // once then share the board's tables in the cache. The same results, since each threadgroup is one node or
    // record; HUNL 3BP on the M4 8.9 -> 8.0 s (#627).
    std::stable_sort(terminal_ids.begin(), terminal_ids.end(),
                     [&](unsigned a, unsigned b) { return packed_nodes[a].aux < packed_nodes[b].aux; });
    std::stable_sort(paired_ids.begin(), paired_ids.end(), [&](unsigned a, unsigned b) {
      return packed_nodes[packed_nodes[a].child].aux < packed_nodes[packed_nodes[b].child].aux;
    });
    terminal_range = {list.size(), terminal_ids.size()};
    list.insert(list.end(), terminal_ids.begin(), terminal_ids.end());
    pair_range = {list.size(), paired_ids.size()};
    list.insert(list.end(), paired_ids.begin(), paired_ids.end());
    std::stable_sort(allin_ids.begin(), allin_ids.end(), [&](unsigned a, unsigned b) {
      return packed_nodes[a].aux < packed_nodes[b].aux;
    });
    vector<AllinBatch> batches;
    for (unsigned i : allin_ids) {
      const auto& n = packed_nodes[i];
      // The kernel computes one payoff for all four lines. Split even on the same board
      // if the terminal investments or payoffs differ.
      auto fits = [&](const AllinBatch& b) {
        if (b.table != n.aux || b.count == 4) return false;
        for (unsigned p = 0; p < 2; ++p)
          if (b.loss[p][0] != n.loss[p] || b.win_minus_loss[p][0] != n.win[p] - n.loss[p]) return false;
        return true;
      };
      if (batches.empty() || !fits(batches.back()))
        batches.emplace_back().table = n.aux;
      auto& batch = batches.back();
      const unsigned k = batch.count++;
      batch.value_offset[k] = n.value_row * stride;
      for (unsigned p = 0; p < 2; ++p) {
        batch.reach_offset[p][k] = n.reach_offset[1 - p];
        batch.win_minus_loss[p][k] = n.win[p] - n.loss[p];
        batch.loss[p][k] = n.loss[p];
      }
    }
    allin_range = {0, batches.size()};
    size_t round_storage = (betting_rounds.size() + final_bets.size()) * sizeof(RiverRound) +
                           lead_check_rounds.size() * sizeof(PairedRiverRound) +
                           two_bet_rivers.size() * sizeof(TwoBetRiver);
    // every value row and reach the kernels index (value_row * stride + h, reach_offset + h) in 32 bits
    if (uint64_t(value_rows) * stride > index_limit() || std::max(reach_floats[0], reach_floats[1]) > index_limit())
      throw std::runtime_error("tree exceeds Metal index limits");
    check_workspace(g, allow_checkpoint, available, value_rows, size_t(reach_floats[0]) + reach_floats[1], deals_by_node.size(),
                    round_storage, batches.size(), equity_bytes);
    for (int p = 0; p < 2; ++p) {
      r[p] = m.buffer(size_t(reach_floats[p]) * sizeof(float));
      memcpy(r[p].contents, g.init_reach[p].data(), g.num_hands(p) * 4);
    }
    v = m.buffer(size_t(value_rows) * stride * sizeof(float));
    // The river rounds by board too (see the terminals above).
    auto by_board = [](const auto& x, const auto& y) { return x.board < y.board; };
    std::stable_sort(betting_rounds.begin(), betting_rounds.end(), by_board);
    std::stable_sort(final_bets.begin(), final_bets.end(), by_board);
    std::stable_sort(two_bet_rivers.begin(), two_bet_rivers.end(), by_board);
    std::stable_sort(lead_check_rounds.begin(), lead_check_rounds.end(),
                     [](const auto& x, const auto& y) { return x.branches[0].board < y.branches[0].board; });
    round_range = {0, betting_rounds.size()};
    rounds = copy_buffer(betting_rounds);
    two_bet_range = {0, two_bet_rivers.size()};
    two_bet_nodes = copy_buffer(two_bet_rivers);
    lead_check_nodes = copy_buffer(lead_check_rounds);
    lead_check_range = {0, lead_check_rounds.size()};
    bet_check_range = {0, final_bets.size()};
    bet_check_nodes = copy_buffer(final_bets);
    allin_batches = copy_buffer(batches);
    nodes = copy_buffer(packed_nodes);
    node_ids = copy_buffer(list);
    for (auto& entry : deals_by_node) {
      const auto& child = packed_nodes[entry[0]];
      entry = {child.value_row, entry[1] | (child.card << 8)};
    }
    iso = copy_buffer(deals_by_node);
  }

  // pass_mode (a hybrid report, #589): the average strategy, read from the sums bound as the regrets; EV (1) or
  // best response (2), nothing written.
  Replay record(const GameTree& g, unsigned p, bool refresh_reach, AverageMode mode, unsigned pass_mode = 0) {
    auto descriptor = [MTLIndirectCommandBufferDescriptor new];
    descriptor.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
    descriptor.inheritPipelineState = NO;
    descriptor.inheritBuffers = NO;
    descriptor.maxKernelBufferBindCount = 15;
    Replay plan;
    plan.commands = [m.dev newIndirectCommandBufferWithDescriptor:descriptor
                                                  maxCommandCount:reach_levels.size() + levels.size() + 8
                                                          options:MTLResourceStorageModeShared];
    if (!plan.commands) throw std::bad_alloc();
    id<MTLBuffer> buffers[15] = {
        nodes, node_ids,      params[p],           r[0], r[1], v, regrets.output, strategy_sums.output, cards, nil, nil,
        nil,   regrets.input, strategy_sums.input, nil};
    if (pass_mode) buffers[6] = buffers[12] = strategy_sums.input;
    std::string level;  // the profile's label: the tree level of a propagate_reach or update_values command
    auto dispatch = [&](id<MTLComputePipelineState> pipe, Range span, size_t scratch = 0, unsigned y = 1) {
      if (!span.count) return;
      plan.labels.push_back(std::string(pipe.label.UTF8String) + level);
      auto c = [plan.commands indirectComputeCommandAtIndex:plan.count++];
      id<MTLComputePipelineState> selected = pipe;
      const bool policy = early_replay && pipe != terminals && pipe != allins;
      const bool writes_strategy = pipe != terminals && pipe != allins && pipe != propagate_reach;
      const AverageMode average = writes_strategy ? mode : DenseAverage;
      // a report reads the sums where the regrets are (buffers above): in their own words, fp16 or float32
      const bool sums_as_regrets = pass_mode && compact_sums && pipe != terminals && pipe != allins;
      const bool compact = !pass_mode && compact_regrets && pipe != terminals && pipe != allins;
      const bool half_sums = writes_strategy && compact_sums;
      const unsigned pass = writes_strategy ? pass_mode : 0;
      if (compact || half_sums || sums_as_regrets || policy || average != DenseAverage || pass) {
        auto& variants = specialized_pipelines[unsigned(compact) + 2 * unsigned(half_sums) + 4 * unsigned(sums_as_regrets)]
                                              [policy][average][pass];
        if (!variants) variants = [NSMutableDictionary new];
        selected = variants[pipe.label];
        if (!selected) {
          selected = m.pipeline(pipe.label, true, policy, average, compact, half_sums, pass, sums_as_regrets);
          variants[pipe.label] = selected;
        }
      }
      [c setComputePipelineState:selected];
      for (unsigned i = 0; i < 15; ++i)
        if (buffers[i]) [c setKernelBuffer:buffers[i] offset:i == 1 ? span.start * 4 : 0 atIndex:i];
      if (scratch) [c setThreadgroupMemoryLength:(scratch + 15) & ~size_t(15) atIndex:0];
      // The call/fold and terminal scans use just three SIMD groups. On the M4 a 128-thread group
      // beats 256 there, while the fused betting rounds benefit from the extra lanes.
      unsigned width = pipe != allins && pipe != river_pairs && pipe != terminals && stride >= 256 ? 256 : 128;
      [c setBarrier];
      [c concurrentDispatchThreadgroups:MTLSizeMake(span.count, y, 1)
                  threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(pipe.maxTotalThreadsPerThreadgroup, width), 1,
                                                    1)];
    };
    // A hybrid report runs OOP EV, OOP best response, IP EV and IP best response on the same average.
    // The first plan propagates both players. None of the four writes a strategy or changes the roots.
    const bool reuse_reach = pass_mode && !refresh_reach;
    for (size_t i = 0; !reuse_reach && i < reach_levels.size(); ++i) {
      Range span = reach_levels[i][1 - p];
      if (refresh_reach) span = {reach_levels[i][0].start, reach_levels[i][0].count + reach_levels[i][1].count};
      level = " " + std::to_string(i);
      dispatch(propagate_reach, span);
    }
    level.clear();
    buffers[9] = boards[p];
    buffers[10] = indices[p];
    buffers[11] = heroes[p];
    auto O = g.num_hands(1 - p);
    const size_t prefix_bytes = round_bytes[p] - O * sizeof(float);
    dispatch(terminals, terminal_range, std::max(prefix_bytes, (O + 53) * sizeof(float)));
    dispatch(river_pairs, pair_range, prefix_bytes + (2 * O + 53) * sizeof(float));
    buffers[14] = rounds;
    const size_t channel_bytes = round_bytes[p];
    if (channel_bytes * 3 <= m.dev.maxThreadgroupMemoryLength)
      dispatch(river_rounds, round_range, channel_bytes * 3);
    else
      dispatch(wide_rounds, round_range, channel_bytes);
    buffers[14] = bet_check_nodes;
    dispatch(bet_checks, bet_check_range, 2 * channel_bytes);
    buffers[14] = two_bet_nodes;
    if (4 * channel_bytes <= m.dev.maxThreadgroupMemoryLength)
      dispatch(two_bets, two_bet_range, 4 * channel_bytes);
    else
      dispatch(wide_two_bets, two_bet_range, 2 * channel_bytes);
    buffers[14] = lead_check_nodes;
    if (3 * channel_bytes <= m.dev.maxThreadgroupMemoryLength)
      dispatch(lead_checks, lead_check_range, 3 * channel_bytes);
    else
      dispatch(wide_lead_checks, lead_check_range, channel_bytes);
    buffers[14] = allin_batches;
    buffers[9] = equity_tables;
    buffers[10] = equity[p];
    dispatch(allins, allin_range, 0, (g.num_hands(p) + metal_allin_group_hands - 1) / metal_allin_group_hands);
    buffers[9] = iso;
    buffers[10] = perms[p];
    for (size_t i = levels.size(); i-- > 0;) {
      level = " " + std::to_string(i);
      dispatch(update_values, levels[i]);
    }
    return plan;
  }

  void seed_forced_rows(const GameTree& g, const MetalRows& rows, size_t word_size) {
    if (rows.input == rows.output) return;
    const auto* input = static_cast<const uint8_t*>(rows.input.contents);
    auto* output = static_cast<uint8_t*>(rows.output.contents);
    // Every one-action decision of a player reads that player's one shared row (#567): two rows to seed.
    bool seeded[2] = {false, false};
    for (const auto& n : g.nodes) {
      if (n.kind != ANodeKind::Decision || !GameTree::shares_row(n) || seeded[n.player]) continue;
      seeded[n.player] = true;
      const size_t offset = word_size * n.storage;
      const size_t bytes = word_size * g.num_hands(n.player);
      if (memcmp(output + offset, input + offset, bytes) != 0) memcpy(output + offset, input + offset, bytes);
      if (seeded[0] && seeded[1]) break;
    }
  }

  id<MTLCommandBuffer> submit(GameTree& g, Solver& s, int t, bool refresh_reach) {
    const bool compact = s.uses_bfloat_regrets(t);
    const bool half_sums = s.uses_fp16_sums(t);
    const bool bind_regrets = !regrets.input || compact != compact_regrets;
    const bool bind_sums = !strategy_sums.input || half_sums != compact_sums;
    const bool upload_regrets = refresh_reach || bind_regrets;
    const bool upload_sums = refresh_reach || bind_sums;
    if (bind_regrets || bind_sums) {
      replays = {};
      if (bind_regrets) {
        publish_regrets(g);
        regrets = {};
        compact_regrets = compact;
        if (compact) {
          regrets.input = m.buffer(state_bytes / 2);
          regrets.output = m.buffer(state_bytes / 2);
        } else {
          regrets.bind(m, g.regrets, stage_regrets);
        }
      }
      if (bind_sums) {
        publish_sums(g);
        strategy_sums = {};
        compact_sums = half_sums;
        if (half_sums) {
          strategy_sums.input = m.buffer(state_bytes / 2);
          strategy_sums.output = m.buffer(state_bytes / 2);
        } else {
          strategy_sums.bind(m, g.strat, stage_sums);
        }
      }
      refresh_reach = true;
    }
    const bool early = s.sqrt_regret_weights();
    const bool policy_changed = early != early_replay;
    if (policy_changed) {
      early_replay = early;
      replays = {};
    }
    const auto average = s.strategy_average_step(t);
    const AverageMode mode = average.weight == 1.f ? DenseAverage : average.weight == 0.f ? SkipAverage : WeightedAverage;
    write_sums = mode != SkipAverage;
    if (compact_regrets) {
      if (upload_regrets) prepare_regrets(g);
    } else {
      regrets.prepare(g.regrets, upload_regrets);
    }
    if (compact_sums) {
      if (upload_sums) {
        auto* destination = static_cast<uint16_t*>(strategy_sums.input.contents);
        transfer_state(g.strat.data(), destination, g.strat.size(), [](float value) { return fp16_sum_word(value); });
      }
    } else if (!checkpoint.count) {
      strategy_sums.prepare(g.strat, upload_sums);
    }
    if (upload_regrets) seed_forced_rows(g, regrets, compact_regrets ? sizeof(uint16_t) : sizeof(float));
    if (upload_sums) seed_forced_rows(g, strategy_sums, compact_sums ? sizeof(uint16_t) : sizeof(float));
    auto disc = [](double z) { return float(z / (1 + z)); };
    @autoreleasepool {
      auto cmd = m.command(queue);
      const bool symmetrize = t % 4 == 0 && g.perm_all.size() > 1;
      for (unsigned phase = 0; phase < 2; ++phase) {
        unsigned p = phase ^ s.whole_tree_first_player();
        IterationParams args = {unsigned(g.num_hands(0)),
                                unsigned(g.num_hands(1)),
                                unsigned(stride),
                                p,
                                disc(pow(t, s.params.alpha)),
                                disc(pow(t, s.params.beta_at(t))),
                                average.reset ? 0.f : average.discount,
                                unsigned(s.avg_reset || t > s.avg_delay),
                                phase,
                                average.weight,
                                unsigned(s.sums_above_river)};  // a rough solve's (#652): river sums left alone
        memcpy(params[p].contents, &args, sizeof(args));
        const bool refresh_both = phase == 0 && (refresh_reach || policy_changed);
        auto& plan = replays.plans[mode][regrets.slot][strategy_sums.slot][p][refresh_both];
        if (!plan.commands) plan = record(g, p, refresh_both, mode);
        auto enc = m.encoder(cmd);
        id<MTLResource> read[] = {nodes, node_ids, params[p], cards, boards[p], indices[p], heroes[p], rounds,
                                  bet_check_nodes, two_bet_nodes, lead_check_nodes, allin_batches, equity_tables, equity[p], iso, perms[p],
                                  regrets.input, strategy_sums.input};
        id<MTLResource> write[] = {r[0], r[1], v, regrets.output, strategy_sums.output};
        [enc useResources:read count:sizeof(read) / sizeof(read[0]) usage:MTLResourceUsageRead];
        [enc useResources:write
                    count:sizeof(write) / sizeof(write[0])
                    usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        if (metal_profile().on) {
          [enc endEncoding];
          m.finish(cmd);
          for (NSUInteger i = 0; i < plan.count; ++i) {
            auto one = m.command(queue);
            auto e = m.encoder(one);
            [e useResources:read count:sizeof(read) / sizeof(read[0]) usage:MTLResourceUsageRead];
            [e useResources:write count:sizeof(write) / sizeof(write[0]) usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [e executeCommandsInBuffer:plan.commands withRange:NSMakeRange(i, 1)];
            [e endEncoding];
            m.finish(one);
            auto& entry = metal_profile().spent[plan.labels[i]];
            entry.first += one.GPUEndTime - one.GPUStartTime;
            ++entry.second;
          }
          cmd = m.command(queue);
        } else {
          [enc executeCommandsInBuffer:plan.commands withRange:NSMakeRange(0, plan.count)];
          [enc endEncoding];
        }
        if (phase == 0 && symmetrize) {
          m.finish(cmd);
          symmetrize_output(s, p);
          cmd = m.command(queue);
        }
      }
      [cmd commit];
      return cmd;
    }
  }

  void symmetrize_output(Solver& solver, unsigned p) {
    solver.symmetrize_root_street(p, static_cast<float*>(regrets.output.contents),
                                  static_cast<float*>(strategy_sums.output.contents));
  }

  void finish_iteration(id<MTLCommandBuffer> cmd, GameTree& g, Solver& s, int t) {
    m.wait(cmd);
    if (t % 4 == 0 && g.perm_all.size() > 1) symmetrize_output(s, 1 - s.whole_tree_first_player());
  }

  RootStats evaluate_and_prepare(GameTree& g, Solver& s, int next) override {
    @autoreleasepool {
      // A speculative step would overwrite the sums being evaluated.
      if (checkpoint.count) return s.root_stats();
      const uint16_t* committed = nullptr;
      const uint16_t* committed_sums = nullptr;
      if (compact_regrets == s.uses_bfloat_regrets(next) && compact_sums == s.uses_fp16_sums(next)) {
        if (compact_regrets) committed = static_cast<const uint16_t*>(regrets.input.contents);
        if (compact_sums) committed_sums = static_cast<const uint16_t*>(strategy_sums.input.contents);
      } else {
        publish_for_cpu(g);
      }
      auto cmd = submit(g, s, next, false);
      RootStats stats;
      try {
        stats = committed || committed_sums ? s.root_stats_from_packed(committed, committed_sums) : s.root_stats();
      } catch (...) {
        [cmd waitUntilCompleted];
        throw;
      }
      finish_iteration(cmd, g, s, next);
      prepared_iteration = next;
      return stats;
    }
  }

  void iterate(GameTree& g, Solver& s, int t, bool refresh_reach) override {
    if (refresh_reach || prepared_iteration != t) {
      @autoreleasepool {
        const bool save = checkpoint.count && (s.strategy_average_step(t).weight != 0.f ||
                                               (t % 4 == 0 && g.perm_all.size() > 1));
        if (save) checkpoint.capture(m, queue, strategy_sums.input);
        try {
          auto cmd = submit(g, s, t, refresh_reach);
          finish_iteration(cmd, g, s, t);
        } catch (...) {
          if (save) checkpoint.restore(g.strat.data());
          throw;
        }
      }
    }
    prepared_iteration = 0;
    if (compact_regrets) {
      std::swap(regrets.input, regrets.output);
      regrets.slot ^= 1;
      regrets_current_on_cpu = false;
    } else {
      regrets.publish(g.regrets);
    }
    if (compact_sums) {
      if (write_sums) {
        std::swap(strategy_sums.input, strategy_sums.output);
        strategy_sums.slot ^= 1;
      }
      sums_current_on_cpu = false;
    } else if (write_sums && !checkpoint.count) {
      strategy_sums.publish(g.strat);
    }
  }
};


// A hybrid solve's device (#589, #582's SubtreeDevice on Apple Silicon): the turn subtrees of a share of the turn
// cards, solved on the GPU in every pass while the CPU walks the others. Memory is shared, so its state is the
// tree's own float32 rows, bound without a copy and updated in place: each subtree's rows are its own, and the
// CPU's walks never touch them. Nothing is uploaded or published, and nothing beyond the GPU's workspace is
// allocated. (Arrays too small to be page-aligned cannot be bound: a small tree's rows are copied to the GPU,
// at the same offsets, and its subtrees' ranges copied back.) Reaches and values are the packed plan's root rows,
// read and written where the GPU has them.
class MetalSubtrees final : public SubtreeDevice {
 public:
  MetalSubtrees(GameTree& tree, uint64_t available, double share, bool river_sums = true) : g(tree) {
    // Every turn subtree under a flop line's deal, with its rows: one range of storage each (the tree is filled
    // depth first), what a copy brings back and what the kernels must reach in 32 bits.
    struct Turn {
      uint32_t node, k;
      uint8_t card;
      size_t lo = SIZE_MAX, hi = 0;
      bool one_action[2] = {false, false};  // reads that player's shared row (#567)
    };
    vector<vector<Turn>> deals;
    size_t shared_end[2] = {0, 0};
    for (uint32_t i = 0; i < g.nodes.size(); ++i) {
      const auto& n = g.nodes[i];
      if (n.kind != ANodeKind::Chance || n.board_len != 3 || g.chances[n.aux].flop_deal) continue;
      auto& turns = deals.emplace_back();
      for (uint32_t k = 0; k < n.num_children; ++k) {
        const uint32_t child = n.first_child + k;
        if (g.nodes[child].kind != ANodeKind::Decision) continue;
        Turn t{child, k, g.chances[n.aux].cards[k]};
        vector<uint32_t> stack{child};
        while (!stack.empty()) {
          const auto& d = g.nodes[stack.back()];
          stack.pop_back();
          if (d.kind == ANodeKind::Decision && GameTree::shares_row(d)) {
            t.one_action[d.player] = true;
            shared_end[d.player] = d.storage + g.num_hands(d.player);
          } else if (d.kind == ANodeKind::Decision) {
            t.lo = std::min<size_t>(t.lo, d.storage);
            t.hi = std::max<size_t>(t.hi, d.storage + size_t(d.num_children) * g.num_hands(d.player));
          }
          if (d.kind == ANodeKind::Decision || d.kind == ANodeKind::Chance)
            for (uint32_t c = 0; c < d.num_children; ++c) stack.push_back(d.first_child + c);
        }
        turns.push_back(t);
      }
    }
    // The GPU's are an even spread of each deal's cards: the k-th is the GPU's when floor((k + 1) * share) passes
    // an integer. Rows past the kernels' 32-bit offsets cannot be the GPU's (#636): where some are, those subtrees
    // stay on the CPU and the GPU takes more of the others, up to all, so that it has about `share` of the rows.
    const uint64_t limit = index_limit() + 1;
    auto fits = [&](const Turn& t) {
      for (int p = 0; p < 2; ++p)
        if (t.one_action[p] && shared_end[p] > limit) return false;
      return t.lo >= t.hi || t.hi <= limit;
    };
    double total = 0, within = 0;
    for (const auto& turns : deals)
      for (const auto& t : turns) {
        const double rows = t.lo < t.hi ? double(t.hi - t.lo) : 0.;
        total += rows;
        within += fits(t) ? rows : 0.;
      }
    const bool all_fit = within == total;
    const double spread = all_fit ? share : std::min(1., share * total / std::max(within, 1.));
    double taken = 0;
    for (const auto& turns : deals) {
      uint32_t j = 0;  // among this deal's subtrees that fit
      for (const auto& t : turns) {
        if (!fits(t)) continue;
        const uint32_t k = all_fit ? t.k : j++;  // all_fit: the cards as before (#589), whatever the limit
        if (std::floor((k + 1) * spread) == std::floor(k * spread)) continue;
        index[t.node] = int(roots.size());
        roots.push_back({t.node, t.card});
        if (t.lo < t.hi) {
          ranges.push_back({t.lo, t.hi - t.lo});
          taken += double(t.hi - t.lo);
        }
      }
    }
    rows_share = all_fit || total <= 0 ? share : taken / total;
    // the limit leaving the GPU next to nothing (the solve loop goes no lower than 5% either)
    if (!all_fit && rows_share < 0.05) throw std::runtime_error("tree exceeds Metal index limits");
    if (roots.empty()) throw std::runtime_error("no turn subtrees for the GPU");
    // what the 16-bit words hold, packed (set_precision): the GPU's rows, and the one-action rows its subtrees share
    for (auto [start, count] : ranges) layout.push_back({start, 0, count, false});
    for (const auto& n : g.nodes)
      if (n.kind == ANodeKind::Decision && GameTree::shares_row(n) && n.storage + g.num_hands(n.player) <= limit &&
          std::none_of(layout.begin(), layout.end(), [&](const Block& b) { return b.tree == n.storage; }))
        layout.push_back({n.storage, 0, size_t(n.num_children) * g.num_hands(n.player), true});
    std::sort(layout.begin(), layout.end(), [](const Block& a, const Block& b) { return a.tree < b.tree; });
    for (auto& b : layout) {
      b.device = half_floats;
      half_floats += b.count;
    }
    // The kernels index the rows in 32 bits (storage + a * hands + h), here the tree's own, bound in place: every row
    // of the GPU's subtrees, and the one-action rows they read, must end within 2^32 floats (#636).
    if (!layout.empty() && layout.back().tree + layout.back().count > limit)
      throw std::runtime_error("tree exceeds Metal index limits");  // cannot be: the roots were chosen to fit
    @autoreleasepool {
      s = std::make_unique<PostflopSolve>(g, available, &roots);
      // The whole of the tree's rows is bound (each share's subtrees are spread through it), so a smaller share
      // would not fit where this does not: the CPU then solves alone. A 16-bit tree has no float32 rows to bind.
      const uint64_t rows = (uint64_t(g.regrets.size()) + g.strat.size()) * sizeof(float);
      // WSOLVER_HYBRID_FLOAT_REFUSED=1 (a developer switch for the tests): every float32 tree is past it
      if (m.dev.currentAllocatedSize + rows > m.dev.recommendedMaxWorkingSetSize ||
          (!g.compressed && std::getenv("WSOLVER_HYBRID_FLOAT_REFUSED")))
        throw std::runtime_error("the tree is larger than the GPU's working set");
      // Nor a float32 tree whose rows, with the workspace, do not fit the memory free now: it would solve paging, where
      // one with nothing in it yet is made 16-bit (Upi::fresh_storage). HUNL SRP Medium on a 16 GB M4: refused at a 75%
      // share by the working set above (2.0 GB of workspace), its 1.8 GB at 65% let it in, 62 s against 46 s 16-bit.
      // Rows resident already (a tree solved before) are outside the free memory and count nothing here.
      if (!g.compressed && s->workspace_peak + untouched_bytes(g.regrets.data(), g.regrets.size() * sizeof(float)) +
                                   untouched_bytes(g.strat.data(), g.strat.size() * sizeof(float)) > available)
        throw std::runtime_error("the tree's float32 rows do not fit beside the GPU's workspace");
      if (!g.compressed) bind();
      // 16-bit words only where the solve's whole footprint with them fits in the memory given (free now): the
      // workspace, the words, and the pages of the tree's rows not resident yet, which converting them makes resident
      // (free memory counts the ones not touched yet; a tree solved before has its rows resident already, outside it).
      // Float32 in place otherwise, as before.
      if (g.compressed) list_rows16();
      // a 16-bit tree's rows of the GPU's share are given back while the words hold them (release_rows): the ones not
      // resident add nothing, the resident ones go back as the words are written (a turn subtree at a time)
      uint64_t rows_bytes = 0, words_bytes = 2 * half_floats * sizeof(uint16_t);
      if (g.compressed) {
        // the given-back pages of each array (released_q counts both): the ones not resident add nothing, the resident
        // ones go back as the words are written (a turn subtree at a time)
        const uint64_t given = can_give_back() ? released_q : 0;
        const uint64_t regrets = untouched_bytes(g.regrets_q.data(), g.regrets_q.size() * sizeof(int16_t));
        if (river_sums) {
          const uint64_t both = regrets + untouched_bytes(g.strat_q.data(), g.strat_q.size() * sizeof(uint16_t));
          rows_bytes = both - std::min(both, 2 * given);
        } else {
          // prune_rare's rough solve (#652): river rows' sums are left alone on both devices (Solver::sums_above_river),
          // so the words of river sums and the tree's river rows of sums are never written. Counted: the regrets, and
          // the pages the other rows' sums write, in the words and in the CPU's rows. (A block with rows written before
          // is converted whole, its river sums' words too: on a fresh rough tree none is.) HUNL SRP Medium's rough tree on a
          // 16 GB M4: the GPU's 75% peaked at 9.1 GB, where counting every sum asked for 11.4.
          const uintptr_t page = uintptr_t(getpagesize());
          auto mark = [&](std::vector<char>& pages, uintptr_t base, uintptr_t lo, uintptr_t hi) {
            for (uintptr_t k = (lo - base) / page; k <= (hi - 1 - base) / page; ++k) pages[k] = 1;
          };
          const uintptr_t w0 = 0;  // the words are mapped: page-aligned, from 0
          std::vector<char> words(half_floats * sizeof(uint16_t) / page + 1, 0);
          for (const auto& [ni, at] : rows16)
            if (const GNode& n = g.nodes[ni]; n.board_len < 5)
              mark(words, w0, at * sizeof(uint16_t), (at + size_t(n.num_children) * g.num_hands(n.player)) * sizeof(uint16_t));
          words_bytes = half_floats * sizeof(uint16_t) + uint64_t(std::count(words.begin(), words.end(), char(1))) * page;
          const uintptr_t s0 = uintptr_t(g.strat_q.data()) / page * page;
          const uintptr_t s1 = (uintptr_t(g.strat_q.data() + g.strat_q.size()) + page - 1) / page * page;
          std::vector<char> rows((s1 - s0) / page, 0);
          for (uint32_t i = 0; i < g.nodes.size(); ++i) {
            const GNode& n = g.nodes[i];
            if (n.kind != ANodeKind::Decision || GameTree::shares_row(n) || n.board_len == 5 || holds_rows(i)) continue;
            const uintptr_t lo = uintptr_t(g.strat_q.data() + g.qo(n));
            if (const size_t count = g.stored_size(n)) mark(rows, s0, lo, lo + count * sizeof(uint16_t));
          }
          std::vector<char> in(rows.size(), 0);
          if (!rows.empty() && mincore(reinterpret_cast<caddr_t>(s0), s1 - s0, in.data()) != 0) std::fill(in.begin(), in.end(), 0);
          uint64_t sums = 0;
          for (size_t k = 0; k < rows.size(); ++k) sums += rows[k] && !(in[k] & MINCORE_INCORE) ? page : 0;
          rows_bytes = regrets - std::min(regrets, given) + sums;
        }
      } else
        rows_bytes = untouched_bytes(g.regrets.data(), g.regrets.size() * sizeof(float)) +
                     untouched_bytes(g.strat.data(), g.strat.size() * sizeof(float));
      half_need = s->workspace_peak + words_bytes + rows_bytes;
      half_fits = half_need <= available &&
                  m.dev.currentAllocatedSize + 2 * half_floats * sizeof(uint16_t) <= m.dev.recommendedMaxWorkingSetSize &&
                  half_floats <= UINT32_MAX;
      // A 16-bit tree (#713): the GPU's share is solved in its words throughout, from the tree's rows decoded node
      // by node, or not at all (a smaller share may fit: make_hybrid tries one, on this message's "memory").
      if (g.compressed && !half_fits)
        throw std::runtime_error("16-bit tree: the GPU's words do not fit in memory");
      if (std::getenv("WSOLVER_HYBRID_DEBUG"))
        std::fprintf(stderr, "GPU profile: hybrid, %zu turn subtrees (%.1f%% of their rows%s), the tree's rows %s; 16-bit words %s (%.2f GB of %.2f)\n",
                     roots.size(), 100 * rows_share, rows_share < share - 1e-9 || rows_share > share + 1e-9 ? ", within the index limit" : "",
                     g.compressed ? "16-bit" : copied ? "copied" : "bound in place",
                     g.compressed ? "throughout" : half_fits ? "where the solve has them" : "do not fit",
                     half_need / 1e9, available / 1e9);
      check = m.buffer(4 * roots.size() * s->stride * sizeof(float));
      if (g.compressed && std::getenv("WSOLVER_HYBRID_DEBUG"))
        std::fprintf(stderr, "GPU profile: the tree's 16-bit rows %.2f GB, given back %.2f GB; words %.2f GB, workspace %.2f GB\n",
                     (g.regrets_q.size() + g.strat_q.size()) * 2e-9, released_q * 2e-9, 4 * half_floats * 1e-9,
                     s->workspace_peak * 1e-9);
    }
  }
  ~MetalSubtrees() override {
    try {
      finish();
      if (released) to_tree();  // the words are the GPU's rows: back into the tree before they go
    } catch (...) {
    }
  }

  double share_taken(double) const override { return rows_share; }
  bool holds_rows(uint32_t node) const override { return node < holds.size() && holds[node]; }
  int root(uint32_t node) const override {
    auto it = index.find(node);
    return it == index.end() ? -1 : it->second;
  }
  // the plan's root rows (PostflopSolve::pack_nodes): written by the host between passes only
  float* reach(int player, int j) override {
    return static_cast<float*>(s->r[player].contents) + size_t(j) * ((g.num_hands(player) + 31) & ~31u);
  }

  void launch(Solver& solver, int t, int phase, int p) override {
    @autoreleasepool {
      if (phase == 0) set_precision(solver, t);
      if (g.compressed && !released) release_rows();
      const bool early = solver.sqrt_regret_weights();
      if (early != s->early_replay) {
        s->early_replay = early;
        s->replays = {};
        refresh_reach = true;
      }
      const auto average = solver.strategy_average_step(t);
      const AverageMode mode = average.weight == 1.f ? DenseAverage : average.weight == 0.f ? SkipAverage : WeightedAverage;
      auto disc = [](double z) { return float(z / (1 + z)); };
      IterationParams args = {unsigned(g.num_hands(0)),
                              unsigned(g.num_hands(1)),
                              unsigned(s->stride),
                              unsigned(p),
                              disc(std::pow(t, solver.params.alpha)),
                              disc(std::pow(t, solver.params.beta_at(t))),
                              average.reset ? 0.f : average.discount,
                              unsigned(solver.avg_reset || t > solver.avg_delay),
                              unsigned(phase),
                              average.weight,
                              unsigned(solver.sums_above_river)};  // a rough solve's (#652): river sums left alone
      memcpy(s->params[p].contents, &args, sizeof(args));
      // p's own reach below the roots is the opponent's last pass's, when that came last: p's strategy has not
      // changed since (#599, as the whole-tree solve). Both after setup, an upload, a report or a new policy.
      const bool both = refresh_reach || p == last_player;
      refresh_reach = false;
      last_player = p;
      auto& plan = s->replays.plans[mode][0][0][p][both];
      if (!plan.commands) plan = s->record(g, unsigned(p), both, mode);
      auto cmd = m.command();
      encode(cmd, unsigned(p), plan);
      [cmd commit];
      std::lock_guard<std::mutex> lock(wait_mu);
      pending = cmd;
      pending_pass = true;
      device_newer = true;
    }
  }
  const float* values(int j) override {
    finish();
    return static_cast<const float*>(s->v.contents) + size_t(j) * s->stride;
  }
  void launch_check() override {
    @autoreleasepool {
      const bool early = s->early_replay;
      s->early_replay = false;  // the average strategy is the sums' plain proportions
      auto cmd = m.command();
      const size_t rows = roots.size() * s->stride * sizeof(float);
      for (unsigned p = 0; p < 2; ++p) {
        IterationParams q{};
        q.hands0 = unsigned(g.num_hands(0));
        q.hands1 = unsigned(g.num_hands(1));
        q.stride = unsigned(s->stride);
        q.p = p;
        q.positive_discount = q.negative_discount = q.average_discount = q.sample_weight = 1.f;
        memcpy(s->params[p].contents, &q, sizeof(q));
        for (unsigned mode = 1; mode <= 2; ++mode) {
          auto& plan = checks[p][mode - 1];
          if (!plan.commands) plan = s->record(g, p, p == 0 && mode == 1, SkipAverage, mode);
          encode(cmd, p, plan);
          // profiled (WSOLVER_GPU_PROFILE), the plan ran already, command by command: copy its values out now, before
          // the next plan overwrites them (queued in cmd, every copy took the last plan's: the reports never fell)
          auto copy = metal_profile().on ? m.command() : cmd;
          auto blit = [copy blitCommandEncoder];
          [blit copyFromBuffer:s->v sourceOffset:0 toBuffer:check destinationOffset:(2 * p + mode - 1) * rows size:rows];
          [blit endEncoding];
          if (copy != cmd) m.finish(copy);
        }
      }
      s->early_replay = early;
      refresh_reach = true;  // the reaches below the roots are the average strategy's now
      [cmd commit];
      std::lock_guard<std::mutex> lock(wait_mu);
      pending = cmd;
      pending_pass = false;
    }
  }
  const float* check_values(int p, bool best_response, int j) override {
    finish();
    return static_cast<const float*>(check.contents) + (size_t(2 * p + best_response) * roots.size() + j) * s->stride;
  }
  void finish() override {
    std::lock_guard<std::mutex> lock(wait_mu);
    if (!pending) return;
    id<MTLCommandBuffer> cmd = pending;
    pending = nil;
    m.wait(cmd);
    const double seconds = cmd.GPUEndTime - cmd.GPUStartTime;  // the first command buffer can report 0 as its start
    if (pending_pass && cmd.GPUStartTime > 0 && seconds > 0 && seconds < 60) passes += seconds;
  }
  bool times_passes() const override { return true; }
  double pass_seconds() override {
    finish();
    std::lock_guard<std::mutex> lock(wait_mu);
    const double seconds = passes;
    passes = 0;
    return seconds;
  }
  // Bound rows are the tree's: nothing to copy either way, unless a command between iterations gave the tree
  // new arrays, which are bound again. Copied rows go back as the GPU's subtrees' ranges, and up whole.
  void publish(GameTree&) override {
    finish();
    if (!device_newer && !released) return;  // given-back rows are written again whether or not the device is newer
    if (compact) {
      to_tree();
      device_newer = false;
      return;
    }
    if (!copied) return;
    for (auto [start, count] : ranges) {
      memcpy(g.regrets.data() + start, static_cast<const float*>(s->regrets.input.contents) + start, count * sizeof(float));
      memcpy(g.strat.data() + start, static_cast<const float*>(s->strategy_sums.input.contents) + start, count * sizeof(float));
    }
    device_newer = false;
  }
  // The last publish of a 16-bit tree's device: the workspace goes first, so that the rows written back do not
  // come on top of it (SRP Medium, M4: a peak of 11 GB otherwise).
  void publish_last(GameTree& tree, bool discard_rivers) override {
    finish();
    if (!g.compressed || (!released && !discard_rivers)) return publish(tree);
    @autoreleasepool {
      s.reset();
    }
    // block by block: its rows into the tree, then its words' pages back to the system (the device goes next)
    const auto* r = static_cast<const uint16_t*>(half_r.contents);
    const auto* q = static_cast<const uint16_t*>(half_s.contents);
    by_blocks([&](const GNode& n, size_t at) {
                if (!discard_rivers || n.board_len < 5) commit_words(n, r + at, q + at);
              },
              [&](uint32_t b) {
                const Block& block = layout[b];
                give_back_pages(half_r.contents, block.device * sizeof(uint16_t), (block.device + block.count) * sizeof(uint16_t));
                give_back_pages(half_s.contents, block.device * sizeof(uint16_t), (block.device + block.count) * sizeof(uint16_t));
              },
              word_blocks);
    released = false;
    device_newer = false;
  }
  void upload(const GameTree&) override {
    finish();
    refresh_reach = true;
    if (g.compressed) {
      // nothing bound: the words come from the rows below
    } else if (g.regrets.data() != bound[0] || g.strat.data() != bound[1] || g.regrets.size() != bound_floats) {
      @autoreleasepool {
        bind();
      }
    } else if (copied) {
      copy_up();
    }
    if (compact && !released) to_compact();  // rows given back: the words hold them, and nothing wrote the tree's
  }

 private:
  // bfloat16 regrets and fp16 sums for the GPU's subtrees where the solver's schedule has them both (regrets from
  // iteration 9, sums to 1024, as a whole-tree solve), in arrays of their own beside the tree's float32 rows:
  // unified memory is the bottleneck on an Apple GPU, so half the bytes is most of a pass. They hold only the GPU's
  // rows, packed (layout), so the plan's row offsets are remapped while they are in use. The tree's rows of the
  // GPU's subtrees are written from them when published, and they from the tree's after an upload.
  void set_precision(const Solver& solver, int t) {
    const bool want = g.compressed || (half_fits && !copied && solver.uses_bfloat_regrets(t) && solver.uses_fp16_sums(t));
    if (want == compact) return;
    finish();
    if (compact) {
      if (device_newer) to_tree();
      remap(false);
    } else {
      const bool fresh_words = !half_r;  // mapped zeros, nothing written yet
      if (!half_r) {
        half_r = g.compressed ? mapped_words() : m.buffer(std::max<size_t>(1, half_floats) * sizeof(uint16_t));
        half_s = g.compressed ? mapped_words() : m.buffer(std::max<size_t>(1, half_floats) * sizeof(uint16_t));
      }
      to_compact(fresh_words);
      remap(true);
    }
    compact = want;
    s->compact_regrets = s->compact_sums = compact;
    s->regrets.input = s->regrets.output = compact ? half_r : float_r;
    s->strategy_sums.input = s->strategy_sums.output = compact ? half_s : float_s;
    s->replays = {};
    for (auto& p : checks)
      for (auto& plan : p) plan = {};
    refresh_reach = true;
  }
  // fresh_words: the words are the zeros they were mapped as. A block whose rows are on pages never touched (a fresh
  // tree's) is then left as it is: the rough solve of prune_rare on a 16 GB M4 touched none of its 5.5 GB of rows or
  // words before the GPU's first pass (the words of river sums, which it leaves alone, never).
  void to_compact(bool fresh_words = false) {
    auto* r = static_cast<uint16_t*>(half_r.contents);
    auto* q = static_cast<uint16_t*>(half_s.contents);
    if (g.compressed) {
      // each decision's rows decoded as the CPU reads them; one-action rows are the zeros they share
      for (const auto& b : layout)
        if (b.shared && !fresh_words) {
          std::fill_n(r + b.device, b.count, uint16_t(0));
          std::fill_n(q + b.device, b.count, uint16_t(0));
        }
      // a block's rows are given back as soon as they are read: the GPU's share is never in both at once. Should a
      // conversion fail part way, the words are written back for the blocks converted (word_blocks) only.
      const bool give = can_give_back();
      word_blocks = 0;
      by_blocks(
          [&](const GNode& n, size_t at) {
            thread_local std::vector<float> tmp;
            const size_t count = size_t(n.num_children) * g.num_hands(n.player);
            tmp.resize(count);
            const float* x = g.regrets_ro(n, tmp.data());
            for (size_t k = 0; k < count; ++k) r[at + k] = bfloat_regret_word(std::bit_cast<uint32_t>(x[k]));
            const float* y = g.strat_ro(n, tmp.data());
            for (size_t k = 0; k < count; ++k) q[at + k] = fp16_sum_word(y[k]);
          },
          [&](uint32_t b) {
            ++word_blocks;
            if (!give) return;
            released = true;
            give_back_pages(g.regrets_q.data(), block_q[b].first * sizeof(uint16_t), block_q[b].second * sizeof(uint16_t));
            give_back_pages(g.strat_q.data(), block_q[b].first * sizeof(uint16_t), block_q[b].second * sizeof(uint16_t));
          },
          SIZE_MAX, [&](uint32_t b) { return fresh_words && b < block_q.size() && never_touched(block_q[b]); });
      word_blocks = SIZE_MAX;
      return;
    }
    for (const auto& b : layout) {
      transfer_state(g.regrets.data() + b.tree, r + b.device, b.count,
                     [](float value) { return bfloat_regret_word(std::bit_cast<uint32_t>(value)); });
      transfer_state(g.strat.data() + b.tree, q + b.device, b.count, [](float value) { return fp16_sum_word(value); });
    }
  }
  void to_tree() {
    const auto* r = static_cast<const uint16_t*>(half_r.contents);
    const auto* q = static_cast<const uint16_t*>(half_s.contents);
    if (g.compressed) {
      by_blocks([&](const GNode& n, size_t at) { commit_words(n, r + at, q + at); }, [](uint32_t) {}, word_blocks);
      released = false;
      return;
    }
    for (const auto& b : layout) {
      if (b.shared) continue;  // a one-action row: the same zeros on both sides
      transfer_state(r + b.device, g.regrets.data() + b.tree, b.count,
                     [](uint16_t word) { return std::bit_cast<float>(bfloat_regret_bits(word)); });
      transfer_state(q + b.device, g.strat.data() + b.tree, b.count, [](uint16_t word) { return fp16_sum_value(word); });
    }
  }
  // The plan's row offsets into the packed layout (packed), or back to the tree's: every storage field of the nodes
  // and river records, those outside the GPU's rows (the CPU's nodes, unused fields) as they are.
  void remap(bool packed) {
    auto map = [&](unsigned& x) {
      auto it = std::upper_bound(layout.begin(), layout.end(), size_t(x), [](size_t v, const Block& b) { return v < b.tree; });
      if (it == layout.begin()) return;
      --it;
      if (x < it->tree + it->count) x = unsigned(it->device + (x - it->tree));
    };
    auto fields = [&](auto apply) {
      auto* nodes = static_cast<TraversalNode*>(s->nodes.contents);
      for (size_t i = 0; i < g.nodes.size(); ++i) apply(nodes[i].storage);
      auto rows = [&](unsigned* storage) {
        for (int k = 0; k < 4; ++k) apply(storage[k]);
      };
      auto* rounds = static_cast<RiverRound*>(s->rounds.contents);
      for (size_t i = 0; i < s->round_range.count; ++i) rows(rounds[i].storage);
      auto* bets = static_cast<RiverRound*>(s->bet_check_nodes.contents);
      for (size_t i = 0; i < s->bet_check_range.count; ++i) rows(bets[i].storage);
      auto* two = static_cast<TwoBetRiver*>(s->two_bet_nodes.contents);
      for (size_t i = 0; i < s->two_bet_range.count; ++i) rows(two[i].storage);
      auto* leads = static_cast<PairedRiverRound*>(s->lead_check_nodes.contents);
      for (size_t i = 0; i < s->lead_check_range.count; ++i)
        for (auto& b : leads[i].branches) rows(b.storage);
    };
    if (packed) {
      saved.clear();
      fields([&](unsigned& x) {
        saved.push_back(x);
        map(x);
      });
    } else {
      size_t k = 0;
      fields([&](unsigned& x) { x = saved[k++]; });
      saved.clear();
    }
  }
  void bind() {
    auto regrets = MetalRows::shared(m, g.regrets), sums = MetalRows::shared(m, g.strat);
    copied = !regrets || !sums;
    if (copied) {
      regrets = m.buffer(g.regrets.size() * sizeof(float));
      sums = m.buffer(g.strat.size() * sizeof(float));
    }
    float_r = regrets;
    float_s = sums;
    s->regrets.input = s->regrets.output = compact ? half_r : regrets;
    s->strategy_sums.input = s->strategy_sums.output = compact ? half_s : sums;
    if (copied) copy_up();
    s->replays = {};
    refresh_reach = true;
    for (auto& p : checks)
      for (auto& plan : p) plan = {};
    bound[0] = g.regrets.data();
    bound[1] = g.strat.data();
    bound_floats = g.regrets.size();
  }
  void copy_up() {
    if (!g.regrets.empty()) memcpy(s->regrets.input.contents, g.regrets.data(), g.regrets.size() * sizeof(float));
    if (!g.strat.empty()) memcpy(s->strategy_sums.input.contents, g.strat.data(), g.strat.size() * sizeof(float));
    device_newer = false;
  }
  void encode(id<MTLCommandBuffer> cmd, unsigned p, const PostflopSolve::Replay& plan) {
    auto enc = m.encoder(cmd);
    id<MTLResource> read[] = {s->nodes, s->node_ids, s->params[p], s->cards, s->boards[p], s->indices[p], s->heroes[p],
                              s->rounds, s->bet_check_nodes, s->two_bet_nodes, s->lead_check_nodes, s->allin_batches,
                              s->equity_tables, s->equity[p], s->iso, s->perms[p]};
    id<MTLResource> write[] = {s->r[0], s->r[1], s->v, s->regrets.input, s->strategy_sums.input};
    [enc useResources:read count:sizeof(read) / sizeof(read[0]) usage:MTLResourceUsageRead];
    [enc useResources:write count:sizeof(write) / sizeof(write[0]) usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    if (metal_profile().on) {  // WSOLVER_GPU_PROFILE: each command in a buffer of its own, timed (as the whole tree's)
      [enc endEncoding];
      for (NSUInteger i = 0; i < plan.count; ++i) {
        auto one = m.command();
        auto e = m.encoder(one);
        [e useResources:read count:sizeof(read) / sizeof(read[0]) usage:MTLResourceUsageRead];
        [e useResources:write count:sizeof(write) / sizeof(write[0]) usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e executeCommandsInBuffer:plan.commands withRange:NSMakeRange(i, 1)];
        [e endEncoding];
        m.finish(one);
        auto& entry = metal_profile().spent[i < plan.labels.size() ? plan.labels[i] : std::string("hybrid")];
        entry.first += one.GPUEndTime - one.GPUStartTime;
        ++entry.second;
      }
      return;
    }
    [enc executeCommandsInBuffer:plan.commands withRange:NSMakeRange(0, plan.count)];
    [enc endEncoding];
  }

  Metal& m = metal();
  GameTree& g;
  std::unique_ptr<PostflopSolve> s;
  vector<std::pair<unsigned, unsigned>> roots;  // node, the turn card dealt to it
  std::unordered_map<uint32_t, int> index;
  PostflopSolve::Replay checks[2][2];  // [player][EV, best response]
  id<MTLBuffer> check;                 // their root rows: [player][EV, best response][root]
  const float* bound[2] = {nullptr, nullptr};
  size_t bound_floats = 0;
  vector<std::pair<size_t, size_t>> ranges;  // the GPU's subtrees' rows in storage: start, floats
  double rows_share = 0;                     // of the turn subtrees' rows: the share asked for where they all fit
  bool copied = false;                       // the rows are a copy (the tree's arrays could not be bound)
  id<MTLBuffer> float_r = nil, float_s = nil;  // the tree's rows (or their copy)
  id<MTLBuffer> half_r = nil, half_s = nil;    // bfloat16 regrets, fp16 sums of the GPU's rows, packed: while compact
  bool compact = false;
  bool half_fits = false;                      // they fit (constructor)
  uint64_t half_need = 0;                      // the footprint with them
  struct Block {
    size_t tree, device, count;  // floats: where in the tree's rows, where in the packed words
    bool shared;                 // a one-action row (zeros), not the GPU's own
  };
  vector<Block> layout;  // by tree offset
  size_t half_floats = 0;
  // A 16-bit tree: each decision of the GPU's subtrees with rows of its own, and where its rows are in the words
  vector<std::pair<uint32_t, size_t>> rows16;
  vector<uint32_t> rows16_block;  // each one's block in layout
  vector<size_t> by_block;        // rows16 in block order
  vector<std::pair<size_t, size_t>> block_q;  // each block's range of the tree's 16-bit rows (empty: none)
  // ... and the ranges of the tree's 16-bit rows they are (each turn subtree's, filled depth first), in words
  vector<std::pair<size_t, size_t>> q_ranges;
  size_t released_q = 0;  // the words of those ranges given back while the GPU holds them (whole pages)
  size_t word_blocks = SIZE_MAX;  // the blocks (by_blocks order) whose words hold their rows: all but mid-conversion
  vector<uint8_t> holds;  // by node: one of rows16's
  bool released = false;  // they are given back now: the tree's rows of the GPU's share are the words'
  void list_rows16() {
    if (!rows16.empty()) return;
    for (uint32_t i = 0; i < g.nodes.size(); ++i) {
      const GNode& n = g.nodes[i];
      if (n.kind != ANodeKind::Decision || GameTree::shares_row(n)) continue;
      auto it = std::upper_bound(layout.begin(), layout.end(), size_t(n.storage),
                                 [](size_t v, const Block& b) { return v < b.tree; });
      if (it == layout.begin()) continue;
      --it;
      if (it->shared || n.storage >= it->tree + it->count) continue;
      rows16.push_back({i, it->device + (n.storage - it->tree)});
      const size_t b = size_t(it - layout.begin());
      rows16_block.push_back(uint32_t(b));
      holds.resize(g.nodes.size());
      holds[i] = 1;
      // a block's 16-bit rows are one range only where they are laid out as the float32 ones (depth first); compact
      // rows (#239) are laid out in node order, interleaved with others: those are not given back
      if (g.compact_rows) continue;
      if (block_q.empty()) block_q.assign(layout.size(), {SIZE_MAX, 0});
      const size_t lo = g.qo(n), hi = lo + g.stored_size(n);
      block_q[b] = {std::min(block_q[b].first, lo), std::max(block_q[b].second, hi)};
    }
    for (const auto& range : block_q)
      if (range.first < range.second) q_ranges.push_back(range);
    by_block.resize(rows16.size());
    for (size_t i = 0; i < by_block.size(); ++i) by_block[i] = i;
    std::stable_sort(by_block.begin(), by_block.end(), [&](size_t a, size_t c) { return rows16_block[a] < rows16_block[c]; });
    const size_t page = size_t(getpagesize()) / sizeof(uint16_t);
    for (auto [lo, hi] : q_ranges) released_q += 2 * (hi / page > (lo + page - 1) / page ? (hi / page - (lo + page - 1) / page) * page : 0);
  }
  // A 16-bit tree's rows of the GPU's share hold nothing the solve reads while the words hold them: their whole
  // pages go back to the system (mapped again as untouched zeros), and to_tree writes them when the device
  // publishes. SRP Medium on a 16 GB M4: the share's ~0.45-0.75 of the tree's 5.3 GB of rows. Only arrays mapped
  // from the system (ZeroAlloc's large blocks) are remapped.
  // One decision's words into the tree's 16-bit rows, stored as the CPU's walks store them.
  void commit_words(const GNode& n, const uint16_t* r, const uint16_t* q) {
    thread_local std::vector<float> tmp;
    const size_t count = size_t(n.num_children) * g.num_hands(n.player);
    tmp.resize(count);
    for (size_t k = 0; k < count; ++k) tmp[k] = std::bit_cast<float>(bfloat_regret_bits(r[k]));
    g.regrets_commit(n, tmp.data());
    for (size_t k = 0; k < count; ++k) tmp[k] = fp16_sum_value(q[k]);
    g.strat_commit(n, tmp.data());
  }
  // A 16-bit tree's words in memory mapped here, so that the last publish can give each block's back as it is written
  // into the tree's rows (publish_last).
  id<MTLBuffer> mapped_words() {
    const size_t page = size_t(getpagesize());
    const size_t bytes = (std::max<size_t>(1, half_floats) * sizeof(uint16_t) + page - 1) / page * page;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    id<MTLBuffer> b = [m.dev newBufferWithBytesNoCopy:p
                                               length:bytes
                                              options:MTLResourceStorageModeShared
                                          deallocator:^(void* q, NSUInteger n) { munmap(q, n); }];
    if (!b) {
      munmap(p, bytes);
      throw std::bad_alloc();
    }
    return b;
  }
  // Whole pages inside [lo, hi) of a mapped array, remapped as untouched zeros. Best effort: where the remap fails the
  // pages keep what they hold (XNU restores the old mapping when a fixed one cannot be made), and nothing is lost.
  static void give_back_pages(void* base, size_t lo_bytes, size_t hi_bytes) noexcept {
    const uintptr_t page = uintptr_t(getpagesize());
    const uintptr_t a = (uintptr_t(base) + lo_bytes + page - 1) & ~(page - 1), b = (uintptr_t(base) + hi_bytes) & ~(page - 1);
    if (b > a) (void)mmap(reinterpret_cast<void*>(a), b - a, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE | MAP_ANON, -1, 0);
  }
  // fn(node, its words' offset) over rows16 one block at a time (in parallel within it), then done(block)
  template <class Fn, class Done>
  void by_blocks(Fn fn, Done done, size_t blocks = SIZE_MAX, const std::function<bool(uint32_t)>& skip = {}) {
    for (size_t lo = 0, k = 0; lo < by_block.size() && k < blocks; ++k) {
      size_t hi = lo;
      const uint32_t b = rows16_block[by_block[lo]];
      while (hi < by_block.size() && rows16_block[by_block[hi]] == b) ++hi;
      std::function<void(int)> task = [&](int k) {
        const auto [ni, at] = rows16[by_block[lo + size_t(k)]];
        fn(g.nodes[ni], at);
      };
      if (!skip || !skip(b)) pool().parallel_for(int(hi - lo), task);
      done(b);
      lo = hi;
    }
  }
  // whether the tree's 16-bit rows in q's range are all on pages never touched (zeros): not where the system cannot say
  bool never_touched(std::pair<size_t, size_t> range) const {
    if (range.first >= range.second) return false;
    for (const void* p : {static_cast<const void*>(g.regrets_q.data() + range.first),
                          static_cast<const void*>(g.strat_q.data() + range.first)}) {
      size_t page = 0;
      const std::vector<char> data = pages_with_data(p, (range.second - range.first) * sizeof(uint16_t), page);
      if (data.empty() || std::find(data.begin(), data.end(), char(1)) != data.end()) return false;
    }
    return true;
  }
  bool can_give_back() const {
    return released_q && !g.compact_rows && g.regrets_q.size() >= ZeroAlloc<int16_t>::kMapBytes / sizeof(int16_t) &&
           g.strat_q.size() >= ZeroAlloc<uint16_t>::kMapBytes / sizeof(uint16_t);
  }
  void release_rows() {
    if (!can_give_back()) return;
    for (auto [lo, hi] : q_ranges) {
      give_back_pages(g.regrets_q.data(), lo * sizeof(uint16_t), hi * sizeof(uint16_t));
      give_back_pages(g.strat_q.data(), lo * sizeof(uint16_t), hi * sizeof(uint16_t));
    }
    released = true;
  }
  vector<unsigned> saved;  // the plan's storage fields while remapped
  bool device_newer = false;                 // a copy has iterations the tree lacks
  bool refresh_reach = true;                 // the next pass propagates both players' reaches
  int last_player = -1;                      // the player of the last solving pass
  std::mutex wait_mu;
  id<MTLCommandBuffer> pending = nil;
  bool pending_pass = false;  // pending is a solving pass (not a report)
  double passes = 0;          // the GPU's time for the solving passes since pass_seconds
};
}  // namespace

bool metal_available() {
  @autoreleasepool {
    return [MTLCreateSystemDefaultDevice() supportsFamily:MTLGPUFamilyApple7];
  }
}

std::unique_ptr<MetalSolve> make_metal_solve(GameTree& tree, uint64_t available, bool allow_checkpoint) {
  @autoreleasepool {
    return std::make_unique<PostflopSolve>(tree, available, nullptr, allow_checkpoint);
  }
}
std::unique_ptr<SubtreeDevice> make_gpu_subtrees(GameTree& tree, uint64_t available, double share, bool river_sums) {
  return std::make_unique<MetalSubtrees>(tree, available, share, river_sums);
}
void metal_flop_table(const GameTree& g, AllinRunouts& ar, const std::vector<std::array<uint32_t, 4>>& runout_boards) {
  @autoreleasepool {
    auto& m = metal();
    static auto rank = m.pipeline(@"rankhands"), count = m.pipeline(@"countpairs");
    const bool compact = g.compact_tables();
    const unsigned H = compact ? ar.live.size() : g.num_hands(0);
    const unsigned O = compact ? H : g.num_hands(1);
    const unsigned B = runout_boards.size(), Bp = (B + 31) & ~31u;
    const unsigned ip_offset = compact ? 0 : (H + 3) & ~3u;
    if (!H || !O || (compact && H < 2)) return;
    const size_t entries = compact ? size_t(H) * (H - 1) / 2 : size_t(H) * O;
    const unsigned hand_rows = ip_offset + O;
    auto hands = m.buffer(hand_rows * sizeof(array<uint8_t, 2>));
    auto* hand_cards = static_cast<array<uint8_t, 2>*>(hands.contents);
    for (unsigned i = 0; i < H; ++i) {
      unsigned h = compact ? ar.live[i] : i;
      hand_cards[i] = {g.hcard[0][0][h], g.hcard[0][1][h]};
    }
    if (!compact) {
      for (unsigned i = H; i < ip_offset; ++i) hand_cards[i] = hand_cards[0];
      for (unsigned o = 0; o < O; ++o) hand_cards[ip_offset + o] = {g.hcard[1][0][o], g.hcard[1][1][o]};
    }
    auto boards = m.buffer(runout_boards.size() * sizeof(runout_boards.front()));
    memcpy(boards.contents, runout_boards.data(), boards.length);
    const unsigned padded_hands = (hand_rows + 3) & ~3u;
    auto ranks = m.buffer(size_t(padded_hands) * Bp * sizeof(uint32_t)), result = m.buffer(entries * sizeof(uint16_t));
    unsigned dims[] = {hand_rows, B, Bp, 0};
    auto cmd = m.command();
    auto enc = m.encoder(cmd);
    [enc setComputePipelineState:rank];
    [enc setBuffer:boards offset:0 atIndex:0];
    [enc setBuffer:hands offset:0 atIndex:1];
    [enc setBuffer:ranks offset:0 atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(Bp, padded_hands, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:count];
    [enc setBuffer:ranks offset:0 atIndex:0];
    [enc setBuffer:result offset:0 atIndex:2];
    unsigned pair_dims[] = {H, O, Bp, ip_offset};
    int center = compact ? ar.valid : 0;
    [enc setBytes:pair_dims length:sizeof(pair_dims) atIndex:3];
    [enc setBytes:&center length:sizeof(center) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((O + 15) / 16, (H + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    m.finish(cmd);
    if (compact) {
      ar.tri16.resize(entries);
      memcpy(ar.tri16.data(), result.contents, result.length);
    } else {
      ar.e2.resize(entries);
      memcpy(ar.e2.data(), result.contents, result.length);
    }
  }
}
}  // namespace pio
