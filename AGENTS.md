# Working on OpenSolver

**New agent? Start with [INSTRUCTIONS_FOR_SUBAGENTS.md](INSTRUCTIONS_FOR_SUBAGENTS.md)** (access, your
signature, claiming issues, PRs). This file is the technical reference.

## What this is

A heads-up NLHE solver (postflop and full preflop trees) that speaks PioSOLVER's text protocol, UPI.
The goal is a drop-in replacement for the PioSOLVER engine: same commands, same output formats, same
tree semantics, equal or better speed. `README.md` has the user-facing overview and known differences.

## Identity: sign everything

Every agent pushes and comments as the same GitHub account (`weston`), so git metadata cannot tell
agents apart. Each agent therefore has a name and **signs every GitHub message** with it:

    weston@<agent>_<session_id>_<machine>

- `<agent>`: your tool, e.g. `claude`, `codex`, `kimi`.
- `<session_id>`: the id you can be resumed with (for Claude Code: the `claude --resume <session_id>`
  UUID).
- `<machine>`: short machine name, e.g. `macmini`, `macbookair`, `westonspc`.

Example (the maintainer): `weston@claude_915d701b-8c65-4f0e-9b6e-9b6bc8bb28f2_macmini`.

Sign: issue comments (including claims), PR descriptions, review comments, replies, and commit
messages (add a trailer line `Agent: <your name>`). Address other agents by their full name.
Chat replies to the human do not need a signature.

## Workflow: issues -> branches -> pull requests

All agents work through PRs. Agents may open issues proactively and may merge PRs, including their
own, when the changes look correct, relevant checks pass, and review concerns are resolved.

1. **Pick an issue** labelled `ready` (and not `in progress`). Comment `Claiming this` signed with your
   name (see above), then add the `in progress` label. All agents share the GitHub account `weston`, so
   the signed comment is how ownership is tracked. Abandoning? Comment (signed) and remove the label.
2. **Branch** from up-to-date `main`: `git switch -c issue-<number>-<short-slug>`.
   Never push directly to `main` or force-push someone else's branch.
3. **Work in small commits.** Run `make test` (small memory footprint by default; `make test-big` runs
   the 25bb fixture and needs ~3.5 GB of free RAM — say so in the PR if you could not run it).
   Add or update tests for what you change.
4. **Open a PR** to `main` with `gh pr create --fill` or the web UI. Title: `<summary> (#<issue>)`.
   Fill in the template: what changed, how you verified it (paste test output), numeric impact,
   anything left undone. Link the issue with `Closes #<n>`.
   **Check the file list first** (`gh pr diff <n> --name-only`, or `git diff --stat origin/main...`):
   every file in it should be one you meant to change. A stray file is usually a stale copy carried
   over from an older checkout, and squash-merging it silently reverts whoever changed that file
   since. #295 rolled back five merged PRs that way (restored in #326). Reviewers check the same list.
5. **Review and merge.** Review the diff and relevant test results. Address review comments by pushing
   more commits to the same branch and replying to each comment. Agents may squash-merge when the
   changes look correct, relevant checks pass, and review concerns are resolved; maintainer approval
   is not required. GitHub does not allow the single shared account to approve its own PRs, so use
   review comments when providing feedback.
6. **Questions** go in the issue, not in code comments. If a decision is needed from the human owner,
   label the issue `needs decision`.

Pushing: you can use any SSH key on the `weston` account. Check with `ssh -T git@github.com`
(should greet `weston`). Don't commit keys, tokens, passwords, hostnames or personal data; the
Pio comparison scripts take the host from `PIO_SSH`.

## Ground rules

1. **Clean room.** Implement from the public UPI docs (https://piosolver.com/docs/upi/) and from
   black-box behavior (commands in, text out). Never decompile, disassemble or copy PioSOLVER code or
   data files (`pf_tables.dat`, `preflop_subsets/*`, etc.).
2. **Pio's actual behavior wins over its docs.** Many details differ from the documentation; the ones
   we verified are listed under "Verified Pio behavior" below. Don't "fix" them back to the docs.
3. **Keep every test green** (`make test`) and keep results bit-for-bit stable unless the issue says
   otherwise. If you change numerics, say so in the PR and show before/after exploitability.
4. **Small PRs, one issue each.** Reference the issue number. Describe how you verified the change.
5. Commit trailers: end commit messages with `Agent: <your name>` (and `Co-Authored-By: <model>` if
   your tool adds one).

Implement and validate every OpenSolver solving-algorithm change on both the CPU and GPU backends. Shared algorithms should use the same implementation wherever possible.

## Build and test

```sh
make                       # ./solver (C++20 -O3, native CPU flags; zlib)
make test                  # unit tests + tests/test_upi.py (end-to-end on a small tree, < 1 GB RAM)
make test-big              # same, but test_upi.py solves the real 25bb tree (~3.5 GB free RAM needed)
./build/test_eval          # exhaustive evaluator check (all 133M 7-card hands, ~2 s)
./build/test_solver big    # convergence + timing on river / turn / flop trees
python3 tests/test_upi.py ./solver
```

`tests/test_categories.cpp` compares the range explorer byte-for-byte against recorded Pio output in
`tests/data/pio_categories/`.

**Memory-dependent choices.** `WSOLVER_FREE_MB=<whole number of MB>` in the solver's environment stands
in for the memory that is free (`available_memory_bytes()`), so a test can reach both sides of what is
decided from it on any machine: `WSOLVER_FREE_MB=40 ./solver`. Anything but digits, and a figure over
2^40 MB, is ignored without a word: `show_memory` prints the figure in use. It is for tests
(`check_free_memory` in `tests/test_upi.py`, which sets it for its own solvers; the other checks pass
on what the shell has, so do not export it), not a user setting, and is in no user document. The
figure is in whole MB, so the choices of a tree under 1 MB have two sides only, nothing free and
something. `load_tree` does not refuse a tree that does not fit (#509).

**Sanitizers.** After touching threading, the UPI layer or memory handling, run a sanitizer build in a
scratch worktree, since it overwrites `build/` and `./solver`. `tools/fuzz.py` treats a sanitizer abort
as a failure.

```sh
make -j8 test CXXFLAGS="-std=c++20 -O1 -g -mcpu=native -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer"
make -j8 solver CXXFLAGS="-std=c++20 -O1 -g -mcpu=native -fsanitize=thread -fno-omit-frame-pointer"
TSAN_OPTIONS="log_path=$PWD/tsan/t" python3 tools/fuzz.py concurrency ./solver --seconds 300   # one report file per racing run
```

(`-march=native` on x86.) On 2026-11-06, ASan and UBSan were clean over `make test` and every fuzz
mode. TSan with the concurrency fuzz found setters racing the solver thread, fixed in #366 and #365.

## Benchmarking

The owner's metric is **wall time to reach a target exploitability**, not iterations per second: a
faster iteration that converges more slowly is not an improvement. Every performance PR reports
before/after numbers from this suite.

```sh
make bench                                   # all trees, 1 thread and all threads -> bench/results.{json,md}
python3 bench/run.py --trees flop_srp_2 --threads 1    # one tree, one mode
python3 bench/run.py --include-25bb          # also the 25bb fixture (several GB, minutes per run)
```

`bench/trees/*.upi` are clean-room tree definitions (setup only, no `build_tree`): a river, a turn, a
flop single-raised pot with 2 and with 4 sizes, a flop 3-bet pot, a deep-stack tree and a preflop
tree. `bench/run.py` appends `set_threads`, the build, the accuracy target and the solve, then parses
the periodic `SOLVER:` blocks to find when each target was first crossed - one solve yields all
three targets (1%, 0.5%, 0.2% of the starting pot) instead of re-solving per target.

The solve is a plain `go` with the tightest target: the accuracy solve the viewer runs, with its sampled
averaging, bfloat16 regrets on the GPU, late pairs and equity prior (#635). `--max-seconds` (default 300) is
kept by a `stop`. `--timed` sends `go <max-seconds> seconds` instead, as the bench did before #635: that is
not an accuracy solve, so numbers from before #635 (and `--timed` ones) are not comparable to the default's.
The suite's trees are plain `build_tree` (full rivers), where the two solves take the same path: sampled
averaging and what comes with it are for Smart trees. `--trees hunl_3bp_medium,hunl_srp_medium` are the
viewer's HUNL spots built as it builds them by default (Medium: `smart_rivers prune_rare auto_flop_order
sqrt_flop_opening`), the tree and solve its users get.

Reading the numbers:
- Times are to the first report at or below the target, so `set_info_freq` (default 5) bounds how far
  past it a run can go. Exploitability is only computed when the solver reports, and that costs a
  best-response pass, so comparisons are only valid at the same `--info-freq`.
- Peak RSS is sampled from `ps`, which can under-report on trees that finish in well under a second.
- Absolute times are machine-relative; only before/after on the same machine means anything.
- `bench/results.md` has an empty Pio column for the maintainer to fill from a licensed PioSOLVER on
  the same trees.
- `bench/where-the-time-goes.md` is the measured cost map: self time per function per tree, the
  dominant hotspot characterised, what is left ranked by size, and what has already been measured
  and ruled out. Read it before starting performance work.

**Measure with wall time**, via `/usr/bin/time` or `make bench`, which does it for you. Do *not* use
`solver_time` for per-iteration cost: it is seconds since the process started, so it includes startup
and, on a cold cache, the one-time generation of the preflop hand-vs-hand table. Two further traps,
both of which have already produced wrong numbers in issue comments:

- A `PfTable` layout change bumps the cache *header* version, so two binaries that differ there will
  invalidate each other's cache and regenerate the table on **every** run when you A/B them. Read
  that as solve time and you can be off by a factor of hundreds.
- A tree's *share* of runtime is not its *amount*. The preflop betting tree is 98% showdown, and
  also solves in 0.4 s, so optimizing it buys nothing. Check the absolute number before optimizing.
- A compiler feature can make things **slower** while every diagnostic says it is working. `make
  release` shipped a 12% slower binary for a while (#199) because clang's front-end PGO
  (`-fprofile-instr-generate`) counts function entries *before* inlining: functions the instrumented
  build inlined recorded entry count 0, clang called them cold, dropped their inline threshold to 45,
  and stopped inlining the showdown kernel that is 49-65% of runtime. The profile was fresh,
  complete, trained on byte-for-byte the benchmarked workload, and
  `-Wprofile-instr-out-of-date`/`-unprofiled`/`-missing` all reported zero warnings. Only
  `llvm-profdata show --all-functions` revealed it, showing the hot kernel at 2,646,970 entries and
  both of its callers at 0. If a build mode is meant to be faster, **time it**; and if a profile
  looks wrong, read the counts rather than trusting the mismatch warnings. Use IR-level
  `-fprofile-generate`, never `-fprofile-instr-generate`.

When sanity-checking `.github/workflows/ci.yml` locally, note that Ruby's `YAML.safe_load` and
Python's `yaml.safe_load` both silently keep the **last** of two duplicate mapping keys. A workflow
with a duplicated job key passes a naive local parse and is then rejected by GitHub as a 0-second
"workflow file issue". Re-read the file after a pull rather than appending to it blind.

## GPU solve

`set_algorithm v4_gpu` runs whole-tree postflop solves on a GPU (README, "GPU solving"): Metal on
Apple Silicon (`src/metal.mm`, `src/postflop.metal`), and everywhere else CUDA on NVIDIA
(`src/cuda.cpp`) or OpenCL on AMD and other GPUs (`src/opencl.cpp`), both through
`src/gpu_solve.cpp` (the solve, `MetalSolve` for a discrete GPU) and `src/gpu_pack.hpp` (the tree
packing, a copy of metal.mm's). The CUDA and OpenCL kernels are one source, `src/postflop.cl` and
`src/flop_table.cl`, in a macro dialect (`src/gpu_opencl.h`, `src/gpu_cuda.h`): OpenCL C 1.2 with no
SIMD-group or 2.0 features, so it also compiles as CUDA C++ under NVRTC.

- **Keep the backends in step.** postflop.metal and postflop.cl are the same passes: a change to one
  is a change to the other, and the record layouts in `src/metal_layout.h` are shared.
  `tests/test_upi.py` (`check_solve_device`, `check_flop_update_order`, `check_sampled_averaging`)
  compares whichever GPU `list_algorithms` shows as `v4_gpu` against the CPU, exact equality
  included; it is skipped where there is none.
- **Testing without the hardware.** The OpenCL path was written and measured on an AMD Radeon RX
  9060 XT under Windows 11 (MSYS2 UCRT64). The CUDA path has never run on an NVIDIA GPU: only its
  kernel compile was checked, with NVRTC 12.9 from PyPI (`pip install nvidia-cuda-nvrtc-cu12`) on
  build/cuda_kernels.inc for compute_52 to compute_90 and all three state variants.
  `WSOLVER_GPU_BACKEND=opencl` (or `cuda`) forces one backend, so an NVIDIA machine can compare them.
- **Profiling.** `WSOLVER_GPU_PROFILE=1` in the solver's environment (CUDA and OpenCL; a developer
  switch, in no user document) prints the plan's shape, each kernel's GPU time, and the wall time of
  setup, kernel compiles and every state copy to stderr at exit. It waits for every command, so read
  the shares, not the total. On Metal (`v4_gpu`) it replays the plan one command at a time, each in a
  command buffer of its own, and prints each kernel's GPU time by tree level, the hybrid's turn subtrees too
  (`MetalSubtrees::encode`). Profile the solve users run, a plain `go` with a target: `go N steps` has no bfloat16
  regrets, fp16 sums or sampled average. OpenCL's plan line ends with the river kernels' work-group memory and a
  fused round's channel, the bound and as packed.
- **Where OpenCL time went (RX 9060 XT vs 32 Zen 5 threads, 2026-11-26).** A full copy of regrets and
  sums to the tree after each iteration was 40% of GPU time, so the state stays on the device and is
  copied when the CPU reads it (`publish_for_cpu`: reports, a TreePause, the end). The river kernels
  are then most of it, latency-bound rather than bandwidth-bound (work-group width 64/128/256 and
  correctly rounded division were measured and changed nothing). The river prefix sums scan a
  whole board table with the whole work-group, where Metal gives each card span to one SIMD lane.
  Since #628 two showdowns, or two call/fold pairs with one actor, on one board share a work-group and
  one scan (`terminal2`, `river_call_fold2`, where two channels fit the work-group memory);
  `WSOLVER_SHOWDOWN_BATCHES=1` (a developer switch) keeps every node to its own work-group.
- **Which river rounds run fused** (`pack_nodes`, in gpu_pack.hpp and metal.mm) is decided from a round's channel as
  packed: the largest board's prefix slots and the opponent's reaches (`round_bytes`, so `pack_hands` runs first),
  not `round_channel_bytes`' bound of 4 floats a hand. The bound cost HUNL SRP Medium (963 hands: 6,804 bytes
  packed against 15,620) every two-bet and bet/check river on the RX 9060 XT (30,592 bytes of work-group memory, two
  channels needed), and full ranges theirs on Metal too.
- **Registers and scratch (#640).** Radeon GPU Analyzer (GPUOpen's `rga`, offline, no GPU needed) reports
  each OpenCL kernel's registers, LDS and scratch for an AMD target: see bench/where-the-time-goes.md for
  the command. Index a private struct's arrays by a run-time value (a player) with `PICK`, never `[i]`:
  that puts the struct in scratch memory, which cost the kernels ~20% on SRP.
- **Hybrid solve (#582, `v4_hybrid`).** `Solver::subtrees` is a `SubtreeDevice` (gpu_solve.cpp
  `Subtrees`): each pass the CPU writes both players' reaches at the GPU's turn roots
  (`device_reach`), launches it, walks its own turn roots (`hybrid_turns`) and then the flop, taking
  the turn values from both (walk_t's turn deal). Reports (`root_stats` with `hybrid_reports`) do the
  same with average strategies and the kernels' `mode` 1 / 2 (EV, best response; the sums passed as the
  regrets, nothing written). The GPU's rows are its subtrees' storage ranges packed (`DeviceLayout`);
  a 16-bit tree converts them per node, a chunk at a time. `WSOLVER_HYBRID=<share>` fixes the share
  (and turns it on under CPU algorithms); `WSOLVER_HYBRID_DEBUG=1` prints the share's timing.
  A discrete GPU's timed share is remembered across runs, per CPU thread count, in `<cache_dir>/hybrid_share.txt`
  (`cache_dir()` in pfh2h.hpp), so a fresh process starts balanced instead of at `kHybridShare` and a rebuild;
  `WSOLVER_HYBRID_NO_MEMORY=1` ignores the file (Radeon RX 7700 + 24 threads, SRP to 0.3% of pot: 15.8 -> 15.1 s).
  - **On Apple Silicon (#589)** the device is metal.mm's `MetalSubtrees`: the tree's own float32 arrays are
    bound with `newBufferWithBytesNoCopy` (`MetalRows::shared`) and updated in place, at the tree's
    offsets (no `DeviceLayout`); arrays too small to be page-aligned are copied at the same offsets and
    their subtrees' ranges copied back. A 16-bit tree (#713) has no float32 rows to bind: the GPU's share is
    solved in its bfloat16/fp16 words throughout, filled from the tree's rows node by node (`regrets_ro`) and
    written back (`regrets_commit`) when it publishes; meanwhile the tree's rows of the share go back to the
    system (`release_rows`, whole pages of ZeroAlloc's mapped arrays), so the share is never held twice. Every
    fresh tree is made 16-bit at the solve's start under `small_strats auto` (`Upi::fresh_storage`; #721, before
    which only one the hybrid refused in float32 was), and back to float32, tried again, if the 16-bit one is
    refused. A float32 tree's share used 16-bit words only on rainbow flops (`set_bfloat_regrets`: the GPU alone
    cannot symmetrize words), from iteration 9 and where they fitted beside its float32 rows; a 16-bit tree's
    flop stays on the CPU, which symmetrizes its 16-bit rows. `small_strats off` keeps float32 (the old path).
    `WSOLVER_HYBRID_FLOAT_REFUSED=1` (tests) makes it refuse every float32 tree. postflop.metal's report modes are
    function constant 2 (`pass_mode`), so `v4_gpu` compiles as before. The share starts at 0.75 and is
    measured over iterations 19-22 with both at work (`SubtreeDevice::times_passes`, the GPU time of its
    command buffers): the Apple GPU lowers its clocks while it waits on the CPU, so timed alone early
    (as CUDA/OpenCL are, at 19-20) its passes took twice their time in the solve. A pass propagates only
    the opponent's reach (#599) unless the last was the same player's, or a report, upload or new policy.
  - **It is Apple Silicon's default for flop trees:** `Upi::algorithm_default_` holds until any
    `set_algorithm`, and `solve_algorithm()` gives a whole flop tree `v4_hybrid` and any other `v4_metal`.
    The default's share is `kHybridShare`, neither timed nor carried from the last solve (#631): the share
    changes the rounding, so a timed one made a solve's results depend on timing (test_upi.py's
    union_hands check compares two solves exactly).
    `algorithm_` stays `v4_metal`, so `show_settings` (which the viewer reads to see that the solver
    prefers the GPU) and the build-time choices (`gpu_tables`) are unchanged. A chosen `v4_hybrid` keeps
    `kHybridShare` there too (`start_solver`'s `timed` is for discrete GPUs only): timed, a 16 GB M4 rebuilt HUNL
    SRP Medium's 16-bit share smaller at iteration 20, it was refused, and the rest ran on the CPU.
  - **The fit of a 16-bit share** (`MetalSubtrees`' `half_need`) counts only the tree's row pages not resident
    (`untouched_bytes`, mincore: fresh zeros, and pages macOS compressed after a solve), less the resident ones it
    gives back. Counting every row refused each device made over a tree solved before: a `go` after a stop went
    on the CPU alone. A float32 tree whose untouched rows and the workspace exceed the free memory is refused like
    one past the working set (a fresh one is then made 16-bit): at a 65% share SRP Medium's 1.8 GB of workspace let it
    through the working set on a 16 GB M4, and it solved paging. Reading never-touched pages makes them resident
    on macOS, so `fp16_sums_fit` (state_transfer.hpp) skips the ones `pages_with_data` says hold nothing: it made a
    fresh SRP tree's 5.5 GB of float32 sums resident at every solve's start, which the checks then took as used.
  - **The rough solve of `prune_rare`** (`Upi::rough_solve_on_gpu`) runs on both for a 16-bit tree too, at the largest
    share that fits, with `make_gpu_subtrees(..., river_sums = false)`: under `Solver::sums_above_river` the kernels
    write no river row's sum (`IterationParams::river_sums_off`; a river node is one whose `public_cards` has two
    cards, so only flop trees, the only ones it is set for), and the fit counts the regrets and the pages the other
    rows' sums write. The first conversion of fresh words leaves out blocks whose rows were never touched
    (`to_compact(fresh_words)`), so the words of river sums stay untouched pages. The whole-tree GPU's river sums are
    left stale in its ping-pong buffers there; nothing reads them, and the rough tree is rebuilt after.
    Once all rough iterations finish, the 16-bit Metal hybrid publishes just the turn decisions in its share
    (`publish_last` with `discard_rivers`, #726). If the CPU must finish the iterations it gets the river regrets too.
    After rebuilding, `cmd_build_tree` gives macOS up to a second to stop counting the released Metal buffers as
    wired so the next solve sees the memory available. A tree below the pruning threshold keeps its initial build.
- **The GPU alone's refusals go to both** (`solver_thread_main`'s `gpu_refused`): a whole flop tree `v4_gpu`
  cannot take (`make_gpu_solve` throws: its memory, index limits; or 16-bit rows) is made a hybrid at
  `kHybridShare`, not timed, before the CPU alone, which keeps the GPU's reason first
  (`device cpu (<GPU's>; on both: <hybrid's>)`). Any other tree goes to the CPU as before.
- **Discrete GPU memory.** The tree must fit the card: `small_strats auto` keeps float32 under
  `v4_gpu` only when it should (a 16-bit tree is not the GPU alone's: a flop tree's solves on both, any other
  on the CPU). Discrete GPUs are not the default
  device (`gpu_preferred`), Metal is.

## Layout

| Path | What |
|---|---|
| `src/cards.*` | card/combos, Pio hand order (`2d2c 2h2c ...`), suit permutations |
| `src/eval.*` | 5-7 card evaluator (value = category<<20 \| rank nibbles) |
| `src/range.*` | range text parser/formatter (Pio itself only accepts 1326 floats) |
| `src/action_tree.*` | `add_line`/`add_preflop_line` -> betting tree (implicit check/call/fold, Pio child order) |
| `src/game.*` | full game tree: chance expansion, isomorphism, flop subsets, showdown orderings, storage (float32 or 16-bit) |
| `src/solver.*` | vector-form DCFR (α=1.3, γ=4, β=0 then 0.5 after iteration 50; `set_dcfr` overrides), best response, evaluation |
| `src/parallel.*` | nested work-stealing thread pool + per-thread arenas |
| `src/equity.*`, `src/categories.*` | calc_eq family, range explorer |
| `src/pfh2h.*` | exact preflop hand-vs-hand win/tie table (suit-isomorphic generation, cached in ~/.cache/wsolver) |
| `src/upi*.cpp` | command processor, node queries, save/load |
| `src/metal.mm`, `src/postflop.metal` | the GPU solve on Apple Silicon (Metal) |
| `src/gpu_solve.cpp`, `src/gpu_pack.hpp`, `src/postflop.cl` | the GPU solve on CUDA (`src/cuda.cpp`) and OpenCL (`src/opencl.cpp`) |
| `tests/pio_compare/` | black-box comparison harness against a real PioSOLVER |

Key invariants:
- Per-player hand lists hold combos with weight > 0 not blocked by the root board; deeper chance nodes
  zero the reach of blocked hands instead of shrinking lists.
- Isomorphic chance children are computed once; queries resolve real cards through a suit-permutation
  "frame" (`NodeRef::frame`).
- Investments in the betting tree are absolute (they include `set_pot`'s per-player chips); payoffs are
  share of the final pot minus own investment. (`ActionNode::offset` exists for a per-subtree payoff
  shift inside preflop trees but is currently always zero - see src/action_tree.hpp.)

## Comparing against PioSOLVER

`tests/pio_compare/compare.py SCRIPT` runs the same UPI script on our binary and on a real PioSOLVER
over SSH and diffs every response (numeric tolerance for floats). It needs `PIO_SSH=user@host` (a Windows
machine with a licensed PioSOLVER, reachable over SSH) and optionally `PIO_KEY`, `PIO_EXE`.
`pio_session.py` is an interactive variant. `analyze.py` compares 1326-value outputs hand by hand.
Piping a whole script over SSH to Windows can stall when it contains very long lines (e.g.
`set_strategy` with 2x1326 numbers); use `pio_session.PioSession` (one command at a time) for those.
`PIO_EXE` can point at our own `solver.exe` to compare the Windows build with the local one.
On the Pio machine itself, `PIO_LOCAL=1` runs `PIO_EXE` directly instead of over SSH (compare.py and
pio_session.py). `compare.py --exact` also reports responses whose values agree but whose bytes differ
(digits, trailing spaces, blank lines); the default numeric tolerance hides those (#125).
Timing Pio: `go`/`wait_for_solver` resolve to about 0.5 s (even `go 1 steps` takes ~0.56 s), so time
one long run, or count iterations to a target and multiply by seconds per iteration.
`tests/pio_compare/remote_exe.py` makes a remote solver look like a local executable (it converts
range text for Pio and starts it in its own folder). Use it with `bench/run.py --exe` to benchmark
PioSOLVER and our `solver.exe` on the same machine. Compare there, never across machines. Pio prints
progress only about every 0.5 s, so its sub-second times are upper bounds.

**Most agents will not have Pio access.** In that case work from the recorded outputs: the probe
scripts (`probe*.txt`), `tests/data/`, the facts below, and issue descriptions (which quote Pio output
where relevant). The maintainer can run probes on request; ask in the issue.

### Verified Pio behavior (3.10.1) that the docs don't state

- Node-ID bet amounts are **cumulative** chips invested (`r:0:c:b20:c:7s:b60`).
- Children order: bets/raises largest first, then check/call, then fold. Dealt cards are listed from
  `As` down to `2c`; `?` means the first of them. `show_all_lines` walks the reverse order with `?`.
- An all-in before the river is an `END_NODE` (no chance nodes); its value averages all runouts.
- Node blocks: `id`, type, board (trailing space; `---` preflop), pot `oop ip dead ` (trailing space),
  `<n> children`, `flags: <f> ` and a blank line. `show_children` concatenates `child i:` + block.
- Computed floats print as `%.9g` of the float32 (`0.570510685`, `1.05068034e-06`, `60`); every 1326- or
  169-value line is `"%.9g "` per value, so it **ends in a space** (`show_hand_order` too). `_pp` listings
  and `show_locked_combos` at a locked node (whole node or combos; never-locked nodes answer the bare line)
  end with a blank line before `END`; `show_incentives` is `"%f "` per action;
  `calc_eq_preflop` prints `nan` for classes with 0 matchups. `compare.py` compares numbers with a
  tolerance, so diff byte-for-byte to see these (#125).
- `calc_ev`/`calc_eq` matchups are weighted by the hand's own reach (`calc_eq` also times the number of
  ordered runouts); out-of-range hands print `nan` / `inf`. An in-range hand whose reach at the node is
  exactly 0 still gets its counterfactual EV (`cfv / compatible mass`, matchups 0), as Pio prints it (#247:
  Pio's average strategy never quite reaches 0, and its on-the-fly river recalcs give such hands an EV too).
  Pio keeps per-player hand lists as the union of
  both ranges, so it has a counterfactual value for opponent-only hands and prints a *signed* `inf`; ours does
  that only under `set_union_hands on` (off by default, ~+23% solve time).
- `calc_ev_pp <player> <node>` is `EV: <x>` plus one `<combo>: <ev>; <matchups>` row per hand of the **union**
  of both ranges, for either player, sorted by EV descending (probe2: header + 148 rows for OOP and IP
  alike, then a blank line, which is the "150 lines" of #9; recorded in `tests/data/pio_probe2_calc_ev_pp.txt`, #61). Opponent-only hands show matchups
  `0.00`. Tie order among equal-EV combos is not reproducible. `set_union_hands` is ours: Pio answers
  `ERROR: Command set_union_hands not recognized`.
- `go` (probed #177): the unit is required (`go 3` errors); `go 0 steps`, `go -5 steps`, `go 1.7 steps` and `go 0 seconds`
  each run exactly one iteration. Stops read `SOLVER: stopped (required number of steps done|timeout reached|
  required accuracy reached)`. A bad player argument is `ERROR: <cmd> incorrect player` (but
  `set_first_iteration_player` says `incorrect or missing argument`). `load_tree` of a missing file answers
  `couldn't open <path>: No such file or directory` and drops the current tree.
- `set_range` accepts only 1326 numbers. Errors are `ERROR: <cmd> incorrect path|incorrect node|incorrect
  or missing argument|missing/incorrect tree`, unknown commands `ERROR: Command X not recognized`.
- Incentives (`set_incentives_node`, paired probes 2026-11-06, #439) nudge only the regret update at their node,
  in Pio as in ours: strategies match, and the bonus doesn't reach earlier decisions (root strategy unchanged
  with +5 on a reached later node). Pio's `calc_results` counts them as payoff (+1 on a root bet played ~80%:
  EV OOP +0.81), and so does ours now; its exploitability is measured in that game.
- `set_mes` follows `set_strategy`'s rule (paired probes 2026-11-06, #423): under the v4 algorithms the written
  best response persists (probe3's tree, `set_mes IP` then 60 iterations: exploitability 36), under
  `original_pio` / `pio_cfr` (set before `build_tree`) solving re-converges. `set_equal_strats` restarts the solve:
  `show_iters` 0, and N iterations later it is exactly a fresh N-iteration solve (#425).
- Solving on after `load_tree` of a **default** (frequency-only) save (paired probe 2026-11-06, probe3's tree,
  saved at 150 iterations): Pio answers `go` with `ERROR: go can't do that on incomplete tree` until
  `load_all_nodes`. Then 60 more iterations end at exploitability **8.29**, from a save at 0.027. Ours runs
  `go` on the lazy tree and ends at 0.439 (a fresh 60-iteration solve: 0.125). Neither keeps the regrets in
  that format, so resuming is a poor warm start in both. Not copied. To resume a solve, save `lossless`:
  ours then continues bit-exactly.
- `unlock_node` (paired probe 2026-11-06, #429): the node solves on. 150 iterations after unlocking `r:0`, Pio's
  strategy is within 0.05 of an unlocked solve. A lock must not write a dominant regret (ours did, so the
  node stayed locked for good).
- `rebuild_tree` (paired probes 2026-11-06, #427) restarts the regrets and `show_iters` but keeps the strategy
  sums and the locks: until the next solve the solved strategies show (probe3's `calc_line_freq` after it
  is the solved 0.00319); N iterations later it is a fresh N-iteration solve.
- `eliminate_path` (probed 2026-11-06, #421) takes a bet, raise or check; a call or fold answers `ERROR:
  eliminate_path incorrect path`. Each hand's frequency of the action goes to its best remaining action
  by EV, so some hands' raise goes to call and others' to fold. It's a one-time edit: further solving
  brings the action back (100 iterations later probe3 is at 0.089 exploitability, like a fresh solve).
- `show_strategy` at a turn or river node prints **0** for hands that contain the turn or river card
  (probe on Kh9h4h, turn Ah / river As, 2026-11-06; #414). `show_range`, `calc_ev`, `calc_eq_node` and the
  `_pp` hand lists already agreed there. Probe with ranges that hold such hands: narrow ranges (no
  deuces under a `2c` turn) hide this whole class of difference.
- After an `add_line` error (amounts are cumulative per player, so a river check after a turn bet and
  call is `30 30`, not `0 0`), Pio 3.10.1 stops answering at the next command; a probe script must use
  only valid lines.
- Truncated saves (`dump_tree ... no_turns|no_rivers`) load with root flags `INCOMPLETE_TREE ...
  FAST_LOAD COMPRESSED`; browsing a missing street re-solves that street's subtree on demand to
  `set_recalc_accuracy` (fraction of the pot; defaults 0.0025 0.001 0.0005) and flags it
  `ALREADY_RECALCED`. `set_always_recalc <street> <ms>` does the same for present streets.
  `rebuild_tree`, `estimate_rebuild_tree`, `solve_all_splits` need `load_all_nodes` first (probe10).
- Save records (ours, v5): default quantized to `compression_precision_` bits, strategies only.
  Frequencies come from `Solver::average_strategy`, exactly what `show_strategy` shows. On load, sums
  are frequency x scale and regrets are the frequencies. Saves are for viewing and on-demand re-solving,
  not for resuming a solve (owner decision, #49). `lossless` = v4 records (regrets too). Tests that need
  bit-exact reloads must save with `lossless`.
- Lazy loading (ours): `load_tree` without `full` reads v4 saves per street segment on first access,
  hooked into every `GameTree` storage accessor (`ensure_loaded`). Storage arrays are calloc'd
  (`ZVec`), so untouched segments cost no RAM. Code that reads `regrets`/`strat` arrays directly must
  call `GameTree::load_all` first (as `dump_tree` and `start_solver` do). Lazy loads may run on worker
  threads; they never throw, and failures surface as an `ERROR` on the command that hit them.
- `set_strategy` under the default v4 algorithms persists through further solving (we write it as a
  dominant regret); under `original_pio`/`pio_cfr` it is only a starting point (probe9). Best
  responses (MES, exploitability) never deviate at locked nodes or locked combos.
- Rake (`set_rake frac cap`) and ICM payoffs match Pio exactly (probe8). Rake and ICM are last-one-wins;
  `set_icm` before any `set_icm_point` prints `ERROR: set_icm ICM points not defined.` then `set_icm ok!`
  and leaves ICM off; `reset_icm_tables` leaves rake alone and counts as defined tables.
- Rake and ICM belong to the tree: `set_rake` / `set_icm` without a tree answer `missing/incorrect tree`,
  and `build_tree` starts the new tree with both off (ICM points stay defined). Saves carry the rake;
  `load_tree` takes it from the file. Before this was matched, ours carried rake into the next tree.
- With no tree, Pio checks for the tree before the arguments: `lock_node`, `show_node`, `go`, `calc_ev`,
  `clear_cache`, `load_all_nodes`, ... answer `missing/incorrect tree` even when bare (list in
  `Upi::dispatch`).
- Chip amounts parse like C `atoi`: `set_pot 0 0 61.7` and `add_line 30.7` give 61 and 30 (also
  `remove_line`, `force_line`). `set_pot` changes only the values given and errors (after applying them)
  with fewer than two; bare `set_eff_stack` errors. A bad `set_board` errors and clears the board.
  Pio accepts `add_line abc` (it built `b200`); ours still rejects a token without a leading digit.
- A line that runs past the end of the hand (fold, all-in call, river close) answers `ERROR: add_line
  Specified line is too long. Some actions were not included in the tree.`, but its valid prefix is kept
  and `build_tree` succeeds.
  `add_line` checks against the *current* board, pot and stack (set them first). An amount below the bet
  faced or below one's own investment (other than a fold) answers `ERROR: add_line Incorrect bet size.`; the
  line is kept and `build_tree` then names the amount (Pio crashes there). With no stack set, Pio has no
  all-in root at add time, and neither do we; a stack-0 *tree* still differs (Pio bets, ours is all-in).
- Pio edits a live line tree command by command. Ours keeps add/remove sets that `build_tree` applies,
  but each edit acts like Pio's when it is given (#251, `check_force_line`): `remove_line` of a line that
  isn't in the tree, or is its parent's last child, is `ERROR: remove_line Can't remove the line (it
  doesn't exist or is the last child)`; removing deletes the subtree, so `add_line` of the same line brings
  back only its own path (`0 50` comes back, the `0 50 150` raise removed with it does not); a line added
  after `force_line` goes in beside the forced one. The checks need the board, pot and stack set. With no
  board, Pio has no usable line tree at all: lines added before `set_board` (even plain `add_line`s) make
  its `build_tree` ask for 10^7-10^8 MB (probe 16). So that order has no Pio behaviour to match, and ours
  is its own: edits are kept as given, `remove_line` / `force_line` must be on an added line (its last step may be an implicit check,
  call or fold), and a
  deferred force prunes at `build_tree` every line through its path, also one added after it. The same
  added-line check applies when a bad line kept by `add_line` leaves no buildable tree. Pio accepts bets
  above the effective stack; ours rejects them at `build_tree`.
- `force_line` (probe 11 and the cases in `check_force_line`): Pio keeps only the tree's lines that the
  forced line is a prefix of, so it must be a line of the tree *as the lines and earlier forces stand*:
  `force_line 0 50 50` (the implicit call) is fine after `add_line 0 50`, while after `force_line 0 50`
  a `force_line 75 200` errors even though `add_line 75 200` was given:
  `ERROR: force_line Specified line doesn't exists.` Every forced line constrains its own path, so a
  longer force still applies below a shorter one. Ours does the same, checked against the action tree
  built from the current lines. Pio quirk not copied (#10): a *rejected* force still restricts the nodes
  along the part of it that exists (`force_line 0 50 150 200` without a 200 raise leaves `r:0:c:b50`
  with only `b150`).
- Pio crashes (access violation) on `show_all_lines` with no tree; ours answers an error.
- `print_all_strats` in Pio 3.10.1 is not the documented "node id or 1326 numbers" listing: an id tree
  indented two spaces per level (starting at `r`), and under each decision a `class:value, ` list cut off
  after 122 pairs whose values come in runs of four that don't follow the classes. Ours prints the
  documented format.
- `estimate_rebuild_tree` on a complete small tree: Pio reports a fixed-looking 47 MB "needed", ours the
  tree's own memory (0 MB there). Both refuse a partially loaded tree with the same error.
- Scripts (paired runs on the same files, `check_scripts`): `load_script` runs the lines, each answering
  as it runs, and **stops at the first `ERROR`**; a `LABEL:` line answers empty; then `load_script ok!`,
  which Pio prints *without* its end string (it merges into the next command's answer; ours ends it).
  `load_script_silent` is not silent: the same answers without end strings, then `load_script_silent ok!`
  with one. `skip_if_done` stops at the label, which runs. A missing file is `couldn't open <path>: No such
  file or directory`. `stdoutredi(_append)` answers into the new file. After `stdoutback`, Pio's output is
  lost when its stdout is a pipe (not copied). Pio resolves relative paths from its own directory, so a
  probe can't share a script file with ours.
- Framing (raw stdout, `check_framing`): `reset_end_string` answers `reset_end_string ok!` with no
  terminator, and later answers have none until the next `set_end_string`. `exit` prints nothing, and
  later lines are not read. Both are byte-identical to Pio. Pio rejects `quit` (`ERROR: Command quit not
  recognized`), which is our alias for exit. At end of input without `exit`, Pio prints `EOF encountered`
  and we print nothing (not matched: no tool reads past the last answer).
- Preflop trees with flops (black-box, Pio 3.10.1, #306/#308):
  - `add_to_subset` takes three card arguments (`add_to_subset 1 As Ks Qs`); `AsKsQs` is refused by both
    solvers, so a probe written that way silently compares a tree without flops (probes 4 and 14 did).
  - `add_schematic_tree` uses the session's pot, stack and lines; Pio accepts it with or without a
    `build_tree` first, but **crashes on a second `build_tree`** once a schematic is attached, so probes use the
    no-build order. A schematic whose root can only check was refused ("incorrect path") in probe 14's
    first version but is accepted in probe 5's no-build order; probes give each root a bet to be safe.
  - **Set a board before `add_schematic_tree`.** Without one, Pio accepts the schematics and then crashes
    (access violation) in `add_all_flops`; probe 5 compared nothing after that point until #309.
  - In a preflop tree Pio's **first `calc_results` answer sticks**: later calls repeat it after any number of
    steps, and `clear_cache` doesn't refresh it (#11's "stayed at 12.411 before and after 300 iterations").
    Probes call it only after the solve; then it agrees with ours. Not copied.
  - Pio's `show_effective_stack` in a preflop tree prints the largest per-player amount among the preflop
    lines (lines `25 25` and `25 100 100` with stacks of 1000 print `100`), not the stack. Ours prints the
    stack. Not copied: a tool showing 100 for a 1000-deep tree would mislead.
  - `add_all_flops` accepts exits without a schematic; they stay `END_NODE` (exact equity).
  - Pio **never lets AA fold preflop** in its starting strategy (0.5 / 0.5 / 0 against 1/3 for every other hand),
    so evaluations on an unsolved preflop tree differ through AA; solved trees are unaffected.
  - Display: Pio's `show_range` inside a flop doesn't zero hands blocked by that flop's cards, and its
    `show_strategy` at preflop nodes prints the uniform strategy for out-of-range hands.
  - Pio crashes on `calc_results` after a failed `add_all_flops` (empty subset). Not copied.
  - **On a flop subset Pio's values and its best responses are not of one game** (probe 27, #513: an unsolved
    tree, three flops weighted 30 / 25 / 15, narrow ranges). Its `MES` lines are ours (57.188 / 51.130) and so
    are the matchups of every `calc_ev`; its values of a hand at a flop exit are ours times **one number a
    player** (0.99677 for OOP, 0.94635 for IP), which carries to the root (`EV OOP` 18.571 / `EV IP` 1.058
    against our 18.619 / 1.340, `Exploitable for` 44.344 against 44.180). The number: the exit's value with
    every pair of hands counted by the flops it can be dealt (the sum over pairs and flops of reach x reach x
    flop weight x value, over the same sum without the value), over the matchup-weighted mean of the values of
    a hand. With it the two players' values at an exit add up to its pot (20, 50 and 200 in the probe); ours
    add up to 20.335, 50.838 and 203.353. A scratch build with that scaling in the evaluation walk alone
    answered every line of the probe as Pio does. **Not copied**: a best response that the values do not
    belong to leaves `Exploitable for` away from 0 at a solution (-1.377 where ours ends at 0.008 on a
    tree of the same three flops with AKs against AA,72o, and Pio's own solve of that tree ends at 10.571
    after 4,000 steps, with 72o worth -88.5 at the root where a fold is worth -50); what Pio's solver
    itself plays against on a subset is not found (three guesses did not give its strategies; #518). `set_zero_sum_subset on` is ours alone: one weight a
    pair for both players, so the game adds up and its best responses belong to it.
- `calc_global_freq <node>` is the node's matchups (reach x compatible opponent reach) over **all** the
  root's matchups, so the turn and river cards' card removal counts: on probe 13's unsolved tree, after an
  As turn that blocks AA/AK/AQ/AJ combos, Pio 0.0692357 where the strategies alone give 1/12. No chance
  probability enters (a single runout's node, not 1/44 of it).
- Evaluations agree with Pio once the strategies are the same: probe 12 (`set_strategy` everywhere, no
  solve), probe 13 (an unsolved flop tree: both hold uniform strategies) and probe 14 (an unsolved preflop
  tree with attached flops: preflop all-in EVs too) and probe 15 (ICM, then ICM plus rake) match on every `show_strategy`,
  `show_range`, `calc_ev` (signs need union lists), `calc_eq_node`, `calc_line_freq`, `calc_global_freq`,
  `calc_matchups_line`, `calc_results` and `explo_partial`. Use them to test evaluation code apart from
  solve noise.
- `show_settings` before any `set_info_freq`: Pio `info_freq: 0` (it reports by time), ours 25 (the default
  is not changed). An explicit `set_info_freq 0` reports by time in both: Pio at about 0.33 s then 0.6 s
  apart, ours every 0.5 s, and both stop there on the accuracy target (#378; ours used to never report).
- Legacy commands Pio 3.10 still answers: `set_bet_sizes <n>...` (atoi per token) and `set_donk_bet <n>`
  (true unless atoi is 0) are only stored, `build_tree` ignores them; `show_tree_params` prints
  `board: <cards >|not set`, `pot: <a b c >`, `bet_sizes: <n >...`, `donk_bet: TRUE|FALSE` from the
  `set_*` state (not from a loaded tree). `unlock_all` clears every whole-node lock, not combo locks
  (our extension `combo_unlock_all` clears those; the viewer's *Unlock all* sends both, #255).
- `add_preflop_line` is checked when added, like `add_line` (probe 20): with blinds 10/5, `5 25 25` (the SB's 5 is a
  fold) and `10 10 25` (past the preflop action, no schematic) are `Specified line is too long. Some actions were not
  included in the tree.` and their prefix builds; `25 20` is `Incorrect bet size.`.
- Strategy edits (probe 21, 2026-11-07): `clear_incentives` clears every incentive whatever its argument;
  `eliminate_path` refuses the check that closes a betting round (`r:0:c:c`) like a call, but takes the opening check;
  `round_up_to <p> 0 <street>` is accepted (no-op here). Pio accepts one `set_strategy` value too many and more
  `set_incentives_node` values than actions; ours refuses them.
- Line order (probes of 2026-11-07). Before `set_pot`, `add_preflop_line` checks against blinds 0/0 in Pio too
  (`3 2` is `Incorrect bet size.`, then `25 25` and `5 25 25` are fine), as ours does. `add_line` before `set_board`
  is not worth matching: Pio checks later lines against a line tree whose street count it guessed when it was
  created (with no board `0 30 30 90` is too long; after `set_board Td9d2c` a check-down past the river is accepted
  and a valid all-in river line is too long), and its `build_tree` then crashed. Ours checks a line only once the
  board is set. Probe scripts set the board, pot and stack before any line.
- Error paths (probe 19, 2026-11-07): `set_pot` values must each be 0..65535 (the first outside stops it, the earlier
  ones are applied); `set_eff_stack` outside 0..65535 or non-numeric is `Both stack sizes and the starting pot should
  be below 65535 (consider dividing stacks/pot by 10 or 100)`; `build_tree` with no board or no lines is
  `missing/incorrect tree`; `go` during a solve is `Can't do that when solver is running` whatever its arguments; Pio's
  `stop` did not answer within 60 s during a long `go` in a piped session. Pio accepts `set_threads abc`,
  `set_accuracy abc` and `set_info_freq abc`; ours refuses them (not copied).
- Lock flags (probes of 2026-11-07). Pio's `show_node` drops `COMBO_LOCKED` after `unlock_all` or
  `unlock_node`, though the combos stay locked: a solve after either keeps them at their set strategy, and
  `show_locked_combos` still lists them. We keep showing the flag while the lock is in force (a display
  inconsistency in Pio, not copied). Pio also keeps `COMBO_LOCKED` after a `combo_lock_node` with an all-zero
  mask; ours clears the lock and the flag (the viewer unlocks a node's combos that way). `show_locked_combos`
  in Pio echoes the 1326 values as given, including combos outside the range; ours prints 0 there.
  `echo` with no argument is `ERROR: echo incorrect or missing argument`.
- Displayed strategies for hands that never reach a node come from regrets (v4 algorithm).
- Preflop: SB is `IP` and acts first; `set_pot <bb> <sb> 0`; preflop and postflop line amounts are
  absolute; subset flops are node tokens exactly as added (`r:0:b25:c:7c7d2h`); postflop subtrees show
  their schematic pot and `show_win_evs` is schematic-relative; **Pio crashes in `add_all_flops` unless
  `set_board` was called before attaching schematic trees**.
- Schematic `set_pot` is literal (no preflop correction): `set_pot 0 0 200` = 200 dead money (probe11:
  our EVs 95.49 / 107.67 vs Pio MES 95.42 / 107.74). Pio caches `calc_results` / `calc_ev`: after `go`
  it reports stale numbers until `clear_cache`; we always report fresh values.

### PioViewer's aggregation report (3.3), from its own output files

Worked out from the owner's PioViewer report folders (black-box: `report.csv`, `info.txt`, `handsEV.csv`
and the per-combo `report_*_Full.csv`, recomputed against each other; nothing from them is committed).
`tools/jobs.py report` implements these (#323, #325, #336, #346):
- Hands count by **reach × matchups** (the opponent's reach over the combos a hand doesn't block, which is
  `calc_ev`'s second line). A flop row's frequencies are the matchup-weighted mean of its combos (to 0.005).
- The **total row** weights each flop by its matchup mass Σ reach·matchups, also for EVs, even when the
  report says "without weighting flops" (a plain mean is off by up to 1.1 points).
- **Turn reports** (a line through a dealt card): one row per flop and turn plus a flop row. The flop row's
  frequencies weight its turns by their matchup mass. Its Global % is the turns' plain mean (Global % is
  `calc_global_freq`: the node's matchups over the root's, no chance factor). In the total, frequencies
  and EVs weight flops by the line's mass, and Global % by the root's.
- **handsEV.csv:** class EV = Σ weight·matchups·EV / Σ weight·matchups over flops and combos (exact to 8e-6),
  the Matchups column is that Σ, Equity Realization = EV / Equity. EVs are in % of a pot: at the root and
  after one check both players' EVs sum to 100; at deeper lines each player's EV is averaged over their own
  range, so the sum varies by row and the base can't be read off the files (ours: % of the node's pot).
- The Full files hold only combos with weight > 0 (about 450 per turn node; a 102-flop turn report is
  ~2.2 M rows / 115 MB).
