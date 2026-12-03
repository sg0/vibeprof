// CPU and memory monitor (VIBEPROF_CPUMEM=1, `vibeprof-srun --cpu-mem-monitoring`): per-phase scheduler,
// CPU-time, page-fault and memory counters, plus hardware cache counters when the kernel allows them.
// Everything here is unprivileged: the process reads its own counters.
//
// Per phase (exclusive, i.e. while the phase is the innermost open one, like the collector's comp/mpi time):
//   main thread:   time on a CPU (thread CPU clock), time ready but waiting for a CPU (run-queue delay from
//                  /proc/thread-self/schedstat, when the kernel keeps it), CPU migrations seen at samples,
//                  hardware counters (perf_event_open on the main thread, user space only): cycles,
//                  instructions, last-level-cache references and misses, L1D read misses, dTLB read misses
//   whole process: user and system CPU time, minor/major page faults, voluntary/involuntary context switches,
//                  block I/O operations (getrusage), resident memory (/proc/self/statm)
// Once per rank: CPUs the process may run on (affinity), OMP_NUM_THREADS, threads at the end, node memory
// total/available and load at start and end, peak resident memory.
//
// Cost: one sample per phase change: about 1.5 us measured without hardware counters, plus one read per counter group.
//   VIBEPROF_CPUMEM=1        enable
//   VIBEPROF_CPUMEM_HW=0     skip the hardware counters
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

struct OsMonitor {
    virtual ~OsMonitor() = default;
    // Called on the thread that called MPI_Init (the main thread): counters follow that thread.
    virtual void on_init() = 0;
    // The innermost phase changes to new_phase: the interval since the last sample goes to the previous one.
    virtual void on_phase_change(uint32_t new_phase) = 0;
    virtual void on_finalize() = 0;
    // Writes the members of the "cpumem" JSON object (no surrounding braces).
    virtual void write_json(FILE * f) = 0;
};

// nullptr unless VIBEPROF_CPUMEM is set to a true value; *why gets a note for the profile's warnings.
OsMonitor * vibeprof_make_os_monitor(std::string * why);
