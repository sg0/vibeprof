# vibeprof — MPI profiling with phase markers, findings and an optional LLM interpretation

vibeprof profiles unmodified MPI (SPMD) applications. It intercepts every MPI call through PMPI
with `LD_PRELOAD`, measures the computation between the calls, and attributes both to optional
application phases (`setup`, `step/halo`, …). The analysis step finds hotspots and their causes,
writes text reports and an interactive HTML report with charts, and can ask a local LLM, run
through `vibeprof_llm` on the same cluster, to interpret the results and suggest improvements.

```
 application ranks                       after the job step
 ┌──────────────────────┐                ┌──────────────────────────────────────────────┐
 │ app code             │                │ vibeprof_report.py                            │
 │  vibeprof_phase_*()   │  rank-*.json   │  analyze: metrics [M#] + findings [F#]       │
 │ libvibeprof.so (PMPI) ├───────────────►│  brief.md / summary.md / report.html / PNGs  │
 │ libmpi               │                │  optional: LLM text + validation (--model)   │
 └──────────────────────┘                └──────────────────────────────────────────────┘
```

## Build

```bash
cmake -S . -B build -DVIBEPROF_BUILD_LLM=OFF && cmake --build build -j    # from the repository root
# or on its own:   cd vibeprof && cmake -B build && cmake --build build -j
```

The repository's top-level build includes the profiler (in `build/vibeprof/`; `-DVIBEPROF_BUILD_LLM=OFF` skips
the llama.cpp engine). `vibeprof-srun`, `tests/gpu_validate.sh` and `apps/build.sh` find the libraries in either
place (or set `VIBEPROF_LIB` / `VIBEPROF_BUILD`). Below, `build/` means that directory.

Produces `libvibeprof.so` (collector, including the GPU backend), `libvibeprof_stub.so` (no-op
markers), `libvibeperturb.so` (fault injection for testing), `vibeprof_toy` (a test program with
known behavior), and for GPU testing `libfakecuda.so` + `gpu_toy_sim` (simulated GPU) and, when
CMake finds nvcc, `gpu_toy` (real GPU). Building needs no CUDA toolkit: CUPTI is loaded at run time.
The Python tools need only the standard library; `--png` needs matplotlib. Call sites are
symbolized with `addr2line`, so build the application with `-g` for file:line sites.
`-DVIBEPROF_BUILD_TESTS=OFF` builds only the three libraries.

**Build the profiler with the application's compilers and MPI.** `libvibeprof.so` is loaded into the
application's processes and links the MPI library of its build environment. On HPE Cray systems each
programming environment has its own Cray MPICH build (`libmpi_gnu_*`, `libmpi_nvidia*`, ...), so a profiler
built under another PrgEnv puts a second MPI library into every rank; `vibeprof-srun` warns when the two
differ. The LLM engine has no such constraint (see the top-level README for split builds).

## Run

```bash
# Slurm
scripts/vibeprof-srun -- srun -N 4 -n 128 ./app args
# any launcher (Cray PALS --env, MPICH/Hydra -genv or Open MPI -x is chosen automatically)
scripts/vibeprof-srun --png -- mpirun -np 8 ./app args
# PBS + Cray PALS (ALCF Polaris)
scripts/vibeprof-srun -- mpiexec -n 64 --ppn 4 --depth 8 --cpu-bind depth ./app args
# short interpretation written by an LLM (runs vibeprof_llm as a separate job step)
scripts/vibeprof-srun --brief --model /models/qwen2.5-7b-instruct-q4_k_m.gguf -- srun -n 128 ./app
```

The wrapper sets `LD_PRELOAD` through the launcher, so only the ranks are profiled, writes the
profile to `vibeprof-<jobid>…/` (Slurm or PBS job id; or `-o DIR`), then builds the report into
`DIR/analysis/`. Rank 0 writes `DIR/started` at `MPI_Init`; every rank writes its profile at
`MPI_Finalize`, so a run that fails, calls `MPI_Abort` or exits without `MPI_Finalize` leaves no
profile. When no profile appears, the wrapper says which of the two cases happened and what to check.
Manual use: `LD_PRELOAD=build/libvibeprof.so VIBEPROF_DIR=prof srun ./app`, then
`tools/vibeprof_report.py prof`.

| Variable | Meaning |
|---|---|
| `VIBEPROF=0` | disable (wrappers forward directly) |
| `VIBEPROF_DIR` | profile directory |
| `VIBEPROF_MAX_INSTANCES` | phase instances kept per phase for trend charts (default 5000) |
| `VIBEPROF_FAKE_PPN=k` | testing only: pretend ranks run k per node |
| `VIBEPROF_LLM_LAUNCHER` | launcher for the LLM step (default `srun -n 2 --overlap` in a Slurm job, with `--mpi=pmix` (or `mpirun -np 2`) when the engine uses Open MPI; `mpiexec -n 2 --ppn 2` with Cray PALS; else `mpirun -np 2`) |
| `VIBEPROF_LAUNCHER_STYLE` | override the launcher detection: `srun`, `openmpi`, `pals`, `hydra` or `env` |
| `VIBEPROF_GPU=auto\|cuda\|none` | GPU measurement (default `auto`: on when an NVIDIA driver with GPUs is found) |
| `VIBEPROF_CUPTI_LIB`, `VIBEPROF_CUDA_LIB` | locations of `libcupti.so` / `libcuda.so.1` if the search below fails |
| `VIBEPROF_GPU_API=0` | do not trace CUDA API calls (lower overhead; no phase attribution of GPU work) |
| `VIBEPROF_KOKKOS_KERNELS=1` | also record each Kokkos `parallel_*` as a phase (host view) |
| `VIBEPROF_CPUMEM=1` | per-phase CPU and memory counters (`vibeprof-srun --cpu-mem-monitoring`, see below) |
| `VIBEPROF_CPUMEM_HW=0` | with `VIBEPROF_CPUMEM`: skip the hardware (cache, TLB, IPC) counters |

## Phase markers (optional)

```c
#include <vibeprof.h>
vibeprof_phase_begin("solve");        /* phases nest: "solve" > "halo" is reported as "solve/halo" */
  vibeprof_phase_begin("halo"); exchange(); vibeprof_phase_end("halo");
vibeprof_phase_end("solve");
vibeprof_mark("regrid");              /* one-off event */
```

C++: `VIBEPROF_SCOPE("halo");`. Fortran: `use vibeprof; call vibeprof_phase_begin("halo")`
(`include/vibeprof.f90`, untested: no Fortran compiler was available). Link `-lvibeprof_stub` to keep markers in
production builds at no cost; preloading `libvibeprof.so` turns them on. Markers do no communication.
Without markers the report still covers ranks, nodes, MPI calls, call sites and traffic.

## GPUs (NVIDIA, CUPTI)

GPU measurement turns on by itself when the node has an NVIDIA driver and GPUs. `libcupti.so` is
looked for in `$VIBEPROF_CUPTI_LIB`, `$CUDA_HOME`/`$CUDA_PATH`/`$NVHPC_CUDA_HOME` (`extras/CUPTI/lib64`),
next to the application's `libcudart`, the library path, and `/usr/local/cuda`. A `module load
cuda` usually suffices. CUDA 11, 12 and 13 are supported by the same binary.

Per rank it records:

- **Kernels:** count, GPU time, min/max, by kernel name and by the phase that *launched* them
  (through the CUPTI correlation id of the launching call).
- **Copies:** direction, host memory kind (pageable/pinned/managed), bytes, GPU time, and whether
  the MPI library issued them.
- **Host time in CUDA calls:** by phase and function. Calls are grouped as synchronize, copy
  (blocking copies wait for the GPU), launch, alloc and other.
- **GPU busy time:** the union of kernel intervals per device, a busy timeline, and GPU busy/idle
  time while the host is in each phase.
- **GPU buffers passed to MPI:** detects GPU-aware MPI.
- **Devices used:** name and PCI bus id, to detect ranks sharing a GPU.

For GPU runs "computation" means CPU work; host time in CUDA calls is counted separately, so CPU
imbalance is not confused with waiting for the GPU. GPU findings:

| Finding | Meaning | Typical fix |
|---|---|---|
| GPU idle during phase X | the GPU waits while the host computes, communicates, allocates or copies | offload or overlap; async kernels before CPU work |
| GPU work imbalance | kernel time per rank uneven in a phase | rebalance by measured kernel time; check the slow GPU |
| MPI staged through host memory | DtoH/HtoD copies matching the MPI volume | GPU-aware MPI with device buffers |
| Copies use pageable memory | slow, host-blocking copies | `cudaMallocHost` / `cudaHostRegister` |
| CUDA allocation costs | `cudaMalloc/Free` in the loop | allocate once, `cudaMallocAsync` pools |
| Many short kernels | launch-bound | fuse kernels, CUDA graphs |
| Synchronizes after every kernel | the host cannot queue work ahead | drop syncs between same-stream kernels |
| Ranks share one GPU | other GPUs on the node unused | `--gpus-per-task=1 --gpu-bind=closest` / `cudaSetDevice(local_rank)` |

The report adds charts for GPU busy/idle by phase, GPU busy per rank and over time, host time in
CUDA calls, top kernels, copies, and the GPUs each rank used. With `--png` it also writes
`gpu_phases.png`, `gpu_kernels.png` and `gpu_timeline.png`.

**Kokkos:** run with `scripts/vibeprof-srun --kokkos …` (sets `KOKKOS_TOOLS_LIBS`): Kokkos profile
regions become phases and kernels are reported under their Kokkos labels instead of the template
names. OpenMP offload and OpenACC kernels are seen through CUPTI with compiler-generated names.

**Validating on your GPUs:** inside an allocation with 2 GPUs on one node,

```bash
cmake -B build && cmake --build build -j          # builds build/gpu_toy with nvcc
tests/gpu_validate.sh real gpu-validate-real      # GPU_AWARE=1 adds the GPU-aware MPI case
```

The script runs `gpu_toy` with injected problems and prints PASS/FAIL per scenario.
Without a GPU, `tests/gpu_validate.sh sim` runs the same scenarios on the simulator.

## CPU and memory counters (`--cpu-mem-monitoring`)

For CPU-only and hybrid CPU-GPU codes, `scripts/vibeprof-srun --cpu-mem-monitoring -- <launcher> ...` adds
per-phase counters that every process can read about itself, without root or eBPF. The collector samples
them at each phase change and attributes each interval to the innermost phase, like its computation and MPI
time.

| Counter | Scope | Source |
|---|---|---|
| on a CPU / waiting for a CPU (run queue) / off the CPU | main thread | thread CPU clock, `/proc/thread-self/schedstat` |
| user and system (kernel) CPU time, cores kept busy | process (all threads) | `getrusage` |
| minor and major page faults, context switches, block I/O | process | `getrusage` |
| resident memory at phase boundaries, peak memory | process | `/proc/self/statm`, `getrusage` |
| core migrations, allowed cores (affinity), `OMP_NUM_THREADS` | main thread / process | `sched_getcpu`, `sched_getaffinity` |
| node memory available and load, at start and end | node | `/proc/meminfo`, `/proc/loadavg` |
| cycles, instructions (IPC), last-level-cache references and misses, L1D and dTLB misses | main thread, user space | `perf_event_open` |

The hardware counters need `kernel.perf_event_paranoid` at 2 or lower, the usual default
(`cat /proc/sys/kernel/perf_event_paranoid`). Where they are not allowed or not available (some virtual
machines and containers), the report says so and the other counters still work. Some kernels do not keep
run-queue delay (schedstats); time waiting for a CPU then counts as off the CPU, also with a note.

Findings:

| Finding | Meaning | Typical fix |
|---|---|---|
| CPU contention in phase X | the main thread is ready but waits for a free core | bind ranks and threads to their own cores, fewer threads than cores, a core left for the OS |
| ranks sleep outside MPI | off the CPU outside MPI (and CUDA) calls: file I/O, pages read from disk, locks, sleeping waits | overlap or batch I/O, read input once, node-local scratch |
| much CPU time in the kernel | system time from first-touch page faults or system calls | allocate once outside the loop, pool allocators, huge pages |
| threads mostly idle | cores kept busy well below `OMP_NUM_THREADS` while the main thread computes | parallelize serial parts, balance threads, merge parallel regions |
| memory-bound on the CPU | low IPC with many last-level-cache misses (main thread) | tiling, contiguous layouts, NUMA first touch |
| many TLB misses | dTLB misses per 1000 instructions high | huge pages, memory-order traversal |
| ranks share cores / not bound | overlapping affinity, or the main thread moves between cores | launcher binding options, `OMP_PLACES`/`OMP_PROC_BIND` |
| node memory nearly full, memory differs between ranks | little memory left at the end; uneven peak memory | fewer ranks per node; balanced data distribution |

CPU contention also shows up as computation in the MPI analysis, so the contention finding names the
imbalance findings of the same phase that it inflates. The report adds a chart of on-CPU, waiting and
off-CPU time per phase, run-queue waiting per rank, and peak memory per rank; the LLM interpretation gets
all of it with metric ids. Limits: per-phase on-CPU, run-queue and hardware counts cover the thread that
called `MPI_Init` (for OpenMP, the master thread); process-wide CPU time covers all threads. Migrations
are only seen at phase changes.

## GPU kernel metrics (NVIDIA Nsight Compute)

The CUPTI measurement above says *when* GPUs are busy or idle. To see *why* a kernel is slow (compute,
memory or latency bound, occupancy, launch configuration, warp stalls), run the same launch line under
Nsight Compute with `--ncu`. It does not use the MPI collector; each selected rank runs under `ncu`
through `scripts/vibeprof-ncu-wrap`, and the other ranks run normally:

```bash
# rank 0 only (default), up to 50 kernel launches
scripts/vibeprof-srun --ncu --brief --model ~/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf -- \
  mpiexec -n 32 --ppn 1 --depth=8 --cpu-bind depth ./tric -b -f graph.bin
# one rank per node, only the triangle-counting kernels, after 10 warm-up launches
scripts/vibeprof-srun --ncu-ranks local0 --ncu-kernels 'tric|count' --ncu-skip 10 -- mpiexec -n 32 --ppn 1 ./tric ...
# a single process driving several GPUs (no MPI launcher)
scripts/vibeprof-srun --ncu --ncu-count 100 -- ./app args
```

| Option | Meaning |
|---|---|
| `--ncu-ranks SPEC` | `0` (default), `all`, `localK` (local rank K on every node) or a list such as `0,4,8-11` |
| `--ncu-set NAME` | ncu section set: `detailed` (default), `basic` (cheaper) or `full` |
| `--ncu-kernels REGEX` | only kernels whose name matches |
| `--ncu-count N`, `--ncu-skip N` | profile at most N launches per process (default 50; 0 = all), after skipping N |
| `--ncu-lockstep` | launch and replay kernels in lockstep across the profiled processes (see below) |
| `--ncu-args STR` | extra ncu options, e.g. `"--section Nvlink_Tables"` (see `ncu --list-sections`) |
| `--ncu-bin PATH` | ncu executable (default `$VIBEPROF_NCU`, else `ncu` on `PATH`) |

Reports go to `DIR/ncu/rank-NNNNNN.ncu-rep` (one per profiled process; open them in the Nsight Compute GUI for
source-level detail), with ncu's log next to each. The report step exports them with `ncu --import ... --csv`
(also `tools/vibeprof_report.py DIR --ncu-bin PATH`, or `tools/vibeprof_ncu.py DIR` for a text summary) and
merges all ranks and GPUs: per kernel (share of profiled kernel time, duration, SM and memory throughput
as % of peak, DRAM bandwidth, achieved and theoretical occupancy, registers, block and grid size, waves,
warp stall reasons, global-load coalescing) and per GPU (rank, node, device, so one process driving several
GPUs is split by device). Findings:

| Finding | Meaning | Typical fix |
|---|---|---|
| latency-bound | SM and memory throughput both below 60% of peak | more parallelism per SM, hide latency (occupancy, ILP), fix the main stall reason |
| memory-bound / compute-bound | one unit above 60% and ahead of the other | fewer bytes (tiling, reuse, fusion) / Tensor Cores, less arithmetic |
| does not fill the GPU | fewer than one wave of blocks | more, smaller blocks; batch launches; concurrent streams |
| occupancy capped | a launch limit (registers, shared memory, blocks per SM) caps warps per SM | `__launch_bounds__`, less shared memory, other block size |
| achieved occupancy well below theoretical | uneven warps or a partial last wave | balance work per block, grid size |
| scattered global loads | many 32-byte sectors per load request | coalesced layout (SoA), sorted indirect accesses |
| slower on one GPU | the same kernel takes longer on one GPU | uneven work, or more remote (peer/host) memory, NVLink path |
| many very short kernels | kernels under 10 µs take a large share | fusion, CUDA graphs |

Nsight Compute's own rule results for the top kernels are shown as well. With `--brief --model`, the LLM gets
these metrics and findings (cited by id and validated as for MPI data) and answers `--ask` questions about them.
Use `-o DIR` of an earlier MPI run to put the Nsight Compute reports into the same profile: the report then
covers both, with the GPU kernel findings marked as shares of profiled kernel time.

**Multi-GPU and multi-process cases.**

- **Several processes per node, or one process with several GPUs:** each profiled process gets its own report.
  Kernels are attributed to their GPU.
- **Kernels that wait for each other across processes:** this covers NCCL and NVSHMEM kernels, and kernels
  that spin on flags in CUDA IPC/VMM peer memory written by another process's kernel. Under ncu's default
  multi-pass replay these can hang. `--ncu-lockstep` adds
  `--communicator tcp --communicator-tcp-num-peers N --communicator-tcp-hostname <first node> --lockstep-kernel-launch`.
  N is counted from `--ncu-ranks` (`--ncu-peers` overrides it), and the first node of the job is the server,
  so the profiled ranks must include one on that node.
- **Kernels with side effects on memory that replay does not restore:** for example, atomics into a peer GPU's
  buffer. Replaying such kernels can change the application's results. Use `--ncu-args "--replay-mode application"`,
  which needs a deterministic run, or profile those kernels separately.

**Cost.** Each profiled kernel runs many times (once per group of metrics), with caches flushed and clocks locked
(`--clock-control base` by default in ncu). Profiled kernels are serialized, and other ranks wait for the profiled
ones at their next synchronization. Durations therefore compare kernels with each other, not with production
timing; use the CUPTI measurement (plain `vibeprof-srun`) for that. To keep the cost bounded, profile few
ranks, a kernel filter and a capped launch count, and start with `--ncu-set basic` for long kernels. If ncu
reports `ERR_NVGPUCTRPERM`, the system does not let users read GPU performance counters. `vibeprof-srun`
says so, and the site has to allow it.

## Comparing two profiles

`tools/vibeprof_compare.py BASELINE NEW` compares two profiles of the same application, for example before
and after a code change, two node counts or two systems. Both are analyzed exactly as for a single report,
and the comparison then:

- lists configuration differences that make the runs unequal (ranks, nodes, program line, MPI library, data
  collected);
- matches metrics by name and gives the change of each (relative, or in percentage points for shares);
- splits the change of each significant phase into computation, MPI and waiting;
- matches the findings of both runs: resolved, new, and still present with their impact in each run.

```bash
tools/vibeprof_compare.py vibeprof-7895835.234508 vibeprof-7898580.085321            # rule-based
tools/vibeprof_compare.py BASE NEW --brief --model ~/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --launcher "mpiexec -n 2 --ppn 2" --ask "Did the new partitioning reduce the MPI waiting?"
```

Outputs go to `NEW/analysis/compare-<BASELINE name>/` (or `-o DIR`): `compare.md`, `compare.html` (verdict,
main changes, configuration differences, comparison findings, phase times side by side, all changed metrics),
`compare-facts.txt` and `compare.json`. With `--model`, the LLM writes a comparison brief (`--brief`) or report
from the comparison facts; every number has an id and the text is validated as for a single profile. The LLM
options (`--launcher`, `--llm-bin`, `--ask`, `--model-stage`, ...) are those of `vibeprof_report.py`, and
`--label-base`/`--label-new` name the runs in the text. Profiles with different data (e.g. MPI-only against
Nsight Compute-only) share no metrics; the comparison then says so and only sets the findings side by side.
Each profile is a single run, so changes of a few percent may be run-to-run noise.

## Outputs (`DIR/analysis/`)

| File | Content |
|---|---|
| `report.html` | self-contained interactive report: summary tiles, interpretation, findings, charts (phases, ranks, imbalance heatmap, traffic matrix, call sites, phase trends, message sizes, nodes), each with a table view; light/dark |
| `brief.md` | verdict, top 3 issues with suggestions (rule-based) |
| `summary.md` | all findings, phase table, top call sites |
| `report.md` | interpretation (LLM or rule-based) + summary |
| `metrics.json`, `findings.json` | every number with its id (`M#`), findings (`F#`) with evidence ids |
| `facts.txt`, `prompts.jsonl` | what the LLM sees |
| `*.png` | static figures (`--png`) |

With `--ncu`, `DIR/ncu/` also holds the `.ncu-rep` reports, their CSV exports and ncu's logs, and the report
adds the GPU kernel section (kernels by time, speed of light, occupancy, warp stalls, time per GPU).

### Relevant output files

To review a run on a laptop, copy only these from `DIR/analysis/`:

| File | Why |
|---|---|
| `report.html` | the report to open: one self-contained file (no network needed) with the interpretation and its validation, findings and all charts |
| `report.md` | the same interpretation and summary as text, for notes or comparing runs |
| `findings.json`, `metrics.json` | optional: the findings (`F#`) and numbers (`M#`) the text cites |
| `facts.txt`, `llm-*.log` | optional: what the LLM was given and its log, if the text looks off |

The rank profiles (`DIR/rank-*.json`, `DIR/run.json`) are needed only to rerun the analysis, which is best
done where they are (`tools/vibeprof_report.py DIR ...`); `llm-*-in.jsonl` / `llm-*-out.jsonl` are intermediate. With `--ncu`, also copy
`DIR/ncu/rank-*.ncu-rep` if you want to open the kernels in the Nsight Compute GUI (they can be large).
One copy (a single login, e.g. with MFA):

```bash
P=/path/on/cluster/vibeprof-<jobid>.<time>
rsync -av --include='report.*' --include='findings.json' --include='metrics.json' --exclude='*' \
  "user@login.host:$P/analysis/" ./vibeprof-run/
# or: scp "user@login.host:$P/analysis/{report.html,report.md,findings.json,metrics.json}" ./vibeprof-run/
```

### What the analysis separates

- **MPI cost vs waiting.** Per MPI operation the time of the rank that spends least is taken as
  the intrinsic cost; the excess on other ranks is waiting for late partners.
- **Causes before symptoms.** Waiting is reported as a consequence of the imbalance or slow node
  that causes it (`caused_by`).
- **Slow node vs uneven work.** A node whose ranks are slower in most phases with significant
  computation is a slow node (hardware, throttling, other jobs); slowness in one phase is
  imbalance of the decomposition. With a single significant phase the finding says it cannot tell.
- Other rules: expensive collectives, many small messages, costly or useless barriers,
  synchronous/blocking sends, phases that get slower over the run, communication- or
  compute-bound runs, marker coverage. Thresholds are in `TH` in `vibeprof_analyze.py`.

### LLM interpretation

`--model` writes the facts sheet into a chat prompt and runs it with `vibeprof_llm`
(`--chat on --temp 0`). `--brief` asks for a short verdict + suggestions; `--map-reduce` writes one
note per top-level phase first, then a combined report (for large profiles). The text is
validated: every `[M#]`/`[F#]` must exist and every number must occur in the data; the result is
shown under the text, and text without citations is flagged as ungrounded. Use an instruction-
tuned model of 7B parameters or more; small models do not follow the citation rules.

**Asking your own questions.** `--ask TEXT` (repeatable) puts free-form performance questions in front of the
model; it answers them first, in an `## Answers` section, then writes the usual report:

```bash
scripts/vibeprof-srun --brief --model /path/to/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --ask "Is this application communication or compute bound?" \
  --ask "Report the severity of load imbalance and possible mitigation strategies" \
  -- srun -n 128 ./app
```

`--ask-file FILE` reads questions from a file: plain text (one per line, `#` comments and blank lines
skipped), a JSON list of strings, or JSON lines with a `question`/`prompt`/`text` field or chat `messages`
(the last user message is used). The answers follow the same rules as the rest of the text (facts only,
numbers cited by id, checked by the validator); a question the measurements cannot answer gets a plain
"cannot tell" plus the measurement that would answer it. Each question adds room to the output budget (and
to the `--brief` word limit). The questions are listed above the text in `report.md`/`report.html`. With
`--map-reduce` they go to the final combined prompt only. On an existing profile:
`tools/vibeprof_report.py DIR --model ... --ask "..."`. (`vibeprof_llm -p` is a different thing: the
engine's prompts file.)

**Getting a model.** Download a single-file GGUF once, e.g. Qwen2.5-7B-Instruct Q4_K_M (4.7 GB). On clusters,
do this on a login node (compute nodes often have no internet) into project storage rather than `$HOME`:

```bash
mkdir -p /path/to/models && cd /path/to/models
curl -L -o Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf
# or: hf download bartowski/Qwen2.5-7B-Instruct-GGUF Qwen2.5-7B-Instruct-Q4_K_M.gguf --local-dir /path/to/models
```

and pass `--model /path/to/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf`. Single-file repositories are simplest; some
official GGUF repositories (e.g. `Qwen/Qwen2.5-7B-Instruct-GGUF`) split larger quantizations into parts.

**Automatic download.** `--model` also takes a Hugging Face file, fetched on first use and cached:

```bash
--model hf:bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf     # optional @revision suffix
```

Files go to `$VIBEPROF_MODEL_DIR` (default `~/.cache/vibeprof/models`); split models fetch every part (name
the first one); interrupted downloads resume; `HF_TOKEN` is sent for gated models and `https_proxy` is honored.
The report step runs where `vibeprof-srun` runs, usually a compute node, so either pre-fetch on a login node
with the same cache directory:

```bash
export VIBEPROF_MODEL_DIR=/path/to/models          # shared by login and compute nodes
tools/vibeprof_model.py hf:bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf   # prints the path
```

or set the site proxy in the job (ALCF Polaris: `export https_proxy=http://proxy.alcf.anl.gov:3128`).
`tools/vibeprof_model.py` also works for the engine directly: `vibeprof_llm -m "$(tools/vibeprof_model.py hf:...)"`.

**Node-local copy.** `--model-stage DIR` (or `VIBEPROF_MODEL_STAGE`) copies the model to node-local storage once
per node before the LLM step loads it, e.g. `--model-stage /local/scratch` on Polaris. The model is memory-mapped
either way, so ranks on a node share one copy of the weights in the page cache; staging keeps the reads off the
shared file system and makes pages the kernel evicts under memory pressure cheap to read back.

**If LLM-based brief is missing.** If despite passing `--brief --model` the report includes rule-based brief 
(excluding LLM brief), check `llm-brief.log` in the `../analysis/`folder, and possibly your job output. For e.g.,
there can be issues when vibeprof is built with a different MPI implementation than the one used to run the 
application.

## Overheads

The collector runs inside each application process: same ranks, nodes, CPU binding and GPUs,
with no extra processes or devices. An application that uses all of a node's cores and GPUs therefore
also pays for the measurement:

- **MPI calls:** two clock reads and a table update per wrapped call (plus a mutex under
  `MPI_THREAD_MULTIPLE`), and a device-pointer query per buffer when GPU measurement is on. The
  computation between calls is not touched; codes with very many small MPI calls are affected most.
- **GPUs:** CUPTI activity records (kernels, copies, memsets) are delivered in 8 MiB host buffers and
  processed by a CUPTI thread inside the process, on the rank's own cores. CUDA API tracing adds about a
  microsecond per CUDA call. `VIBEPROF_GPU_API=0` drops the API tracing (no phase attribution of GPU
  work); `--gpu none` turns GPU measurement off.
- **Memory:** per-rank tables per (phase, operation, call site), up to `VIBEPROF_MAX_INSTANCES` phase
  instances, and the CUPTI buffers.
- **I/O:** each rank writes one JSON file at `MPI_Finalize`, after the application's own work.
- **CPU and memory counters (`--cpu-mem-monitoring`):** one sample per phase change, about 1.5 µs
  measured without hardware counters, plus one read per hardware-counter group. Negligible unless phases
  change hundreds of thousands of times per second.
- **Nsight Compute (`--ncu`):** a separate, much more intrusive mode: kernels are replayed and serialized
  (see "Cost" under GPU kernel metrics). Use it for per-kernel diagnosis, not for timing.
- **After the run:** the analysis and the optional LLM step (including `--model-stage`) start once the
  application has exited. They do not compete with it, but they use job time and the first node's GPUs.

Overhead has not yet been measured on production nodes. To measure it for your application, compare
the run time with `VIBEPROF=0` (library loaded, wrappers forward directly) and without vibeprof.

## Validation

Ground truth comes from `libvibeperturb.so`, preloaded before the collector
(`--lib build/libvibeperturb.so:build/libvibeprof.so`): it slows chosen ranks or nodes (inside the
right phase), delays an MPI operation, inserts barriers, or makes sends synchronous.

Toy program, 2 ranks, 200 iterations, 3 repetitions each:

| Injected | Detected |
|---|---|
| none | nothing (3/3) |
| rank 1 computes 1.5× slower | slow node + imbalance (3/3) |
| application imbalance (`--imbalance 0.5`) | imbalance, never a slow node (3/3) |
| +4 ms per MPI_Allreduce | expensive Allreduce, ≈33–35% of run (3/3) |
| extra barrier per iteration | "barrier every iteration but cheap" note (3/3) |
| 256-byte halos | silent (cheap, correct) |

ECP proxy apps (`apps/build.sh` fetches, adds markers, builds), 2 ranks:

| App | Injected | Detected |
|---|---|---|
| miniFE 80³ | none | nothing / Allreduce cost on 1 of 2 runs (≈6%, real on this machine) |
| miniFE 80³ | rank 1 1.5× slower | slow node + imbalance in `cg/matvec` + waiting in `cg/dot` (2/2) |
| miniFE 80³ | +0.5 ms per Allreduce | expensive Allreduce (2/2) |
| miniFE 80³ | synchronous sends | silent (receives are pre-posted; correct) |
| Quicksilver CORAL2 P1, 50k particles | rank 1 1.5× slower | "node computes more (slow node or uneven work)" — one significant phase, so correctly undecided — + imbalance + waiting in `cycle/tracking` |
| AMG 100³ | none | nothing |
| AMG 100³ | rank 1 1.5× slower | slow node + imbalance in `pcg_solve`, `amg_setup` + waiting |
| AMG 100³ | +2 ms per Allreduce | silent: 130 calls ≈ 0.26 s ≈ 2% of run, below the 5% threshold (correct) |

These runs were on a 2-core VM with a blocking (ch3:sock) MPICH, so timing noise is large;
re-validate on real nodes.

GPU, on the simulated device (`tests/fakecuda`: models streams, kernel and copy durations, host
blocking; delivers CUPTI callbacks and activity records), `tests/gpu_validate.sh sim`, 2 ranks:

| Injected (`gpu_toy` option) | Detected |
|---|---|
| none | nothing (GPUs busy note only) |
| kernel time +50% on rank 1 (`--gpu-imbalance 0.5`) | GPU work imbalance in `step/compute`, MPI waiting as its consequence |
| CPU-only work per step (`--host-us 3000`) | GPU idle in `step/host`, host computing on the CPU |
| 32 MiB halos through host buffers | MPI staged through host memory in `step/halo` |
| the same with device buffers (`--gpu-aware`) | GPU-aware MPI note, no staging finding |
| pageable staging buffers (`--pageable`) | pageable copies |
| `cudaMalloc/Free` every step (`--alloc-each`) | CUDA allocation costs in `step/compute` |
| 40 tiny kernels with a sync after each | synchronizes after every kernel + many short kernels |
| 2 ranks on a 2-GPU node both on GPU 0 (`--bind zero`) | ranks share one GPU while another is unused |
| one rank per GPU (`--bind local`) | nothing |
| CUPTI callbacks unavailable (another tool attached) | warning; kernels counted but not attributed to phases |
| Kokkos regions and labels (`tests/kokkos_hooks_test.c`) | phases `solver`, `solver/assemble`; kernels named `Assemble::matrix`, `Dot` |

## Known limits

- **MPI wrapper layers hide call sites.** Libraries that wrap MPI (hypre's `hypre_MPI_*`,
  PETSc, Trilinos) show the wrapper as the call site (e.g. `mpistubs.c:1172`). Planned:
  optional stack capture (`VIBEPROF_STACK=depth`) and a skip list for wrapper frames.
- **Alternating lateness.** When ranks take turns arriving last (Monte Carlo tracking loops), the
  "fastest rank" estimate of intrinsic collective cost includes some waiting.
- **Not intercepted yet:** persistent requests (`MPI_Send_init`/`MPI_Start*`), MPI-IO, partitioned
  and MPI-4 large-count calls, communicator creation. OpenMP threads inside a rank are counted as
  that rank's computation.
- **MPI ABI:** built against MPICH-ABI headers (MPICH, Intel MPI, Cray MPICH); Open MPI needs its own build.
- **GPU backend not yet run on real GPUs.** CUPTI is loaded at run time and its record layouts
  are declared in `src/cupti_abi.h` from NVIDIA's documentation (checked with static asserts);
  the simulator exercises the logic, not the layouts. A run of `tests/gpu_validate.sh real`
  will confirm them.
- **GPU coverage:** peer-to-peer copies (`MEMCPY2` records), NVTX ranges, unified-memory page
  faults and hardware counters are not recorded. Several GPUs per rank are merged for the
  per-phase busy time. Only one CUPTI client can subscribe to API callbacks: with Nsight Systems
  or another tool attached, kernels are still counted but not attributed to phases (reported as
  a warning).
- **Other GPU vendors:** AMD (rocprofiler-sdk) and Intel (Level Zero) backends are not built;
  `src/gpu_backend.h` is the interface they would implement.
