#!/usr/bin/env python3
"""vibeprof CPU and memory analysis (profiles taken with `vibeprof-srun --cpu-mem-monitoring`).

Each rank profile then has a "cpumem" object (written by src/osmon.cpp): per phase (exclusive time, like the
collector's computation/MPI split) the main thread's time on a CPU, time ready but waiting for a CPU (run
queue), the process's user/system CPU time, page faults, context switches, block I/O, resident memory, CPU
migrations and, when the kernel allows them, hardware counters of the main thread (cycles, instructions,
last-level-cache and L1D misses, dTLB misses). Once per rank: CPU affinity, OMP_NUM_THREADS, node memory and
load at start and end, peak resident memory.

The analysis adds metrics (ids M#) and findings (F#) to the shared registry, so the facts sheet, the LLM
interpretation and its validation work as for the MPI data. Only the Python standard library is needed.
"""
import statistics
from collections import defaultdict

import vibeprof_analyze as LA

TH = {
    "phase_min": 0.01,       # phases below this share of wall get no own findings
    "runq": 3.0,             # % of a phase the main thread waits in the run queue (ready, no CPU free)
    "blocked": 5.0,          # % of a phase the main thread sleeps outside MPI (I/O, page-ins, locks, blocking GPU sync)
    "sys": 20.0,             # % of the process's CPU time in the kernel
    "impact_min": 0.01,      # findings need at least this share of wall per rank
    "idle_threads": 0.5,     # cores kept busy / OMP_NUM_THREADS below this: threads idle
    "mem_avail": 10.0,       # % of node memory still available at the end
    "rss_imb": 1.5,          # peak resident memory, max rank / mean
    "ipc_low": 0.7,          # instructions per cycle (main thread)
    "llc_mpki": 5.0,         # last-level-cache misses per 1000 instructions
    "dtlb_mpki": 1.0,        # dTLB misses per 1000 instructions
    "migr_per_s": 1.0,       # main-thread CPU changes seen per second: not bound to a core
    "top": 8,                # phases listed in the facts sheet
}
FIELDS = ("wall", "run", "wait", "utime", "stime", "minflt", "majflt", "nvcsw", "nivcsw", "inblock", "oublock", "migr", "rss_max")
HW = ("cycles", "instructions", "llc_refs", "llc_misses", "l1d_misses", "dtlb_misses")


def present(ranks):
    return any((r.get("cpumem") or {}).get("phases") for r in ranks)


def parse_cpus(spec):
    out = set()
    for part in (spec or "").split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            if a.isdigit() and b.isdigit():
                out.update(range(int(a), int(b) + 1))
        elif part.isdigit():
            out.add(int(part))
    return out


def _sum_phases(cm, ids):
    acc = defaultdict(float)
    for p in cm["phases"]:
        if ids is None or p["id"] in ids:
            for k in FIELDS:
                if k == "rss_max":
                    acc[k] = max(acc[k], p.get(k, 0))
                else:
                    acc[k] += p.get(k, 0)
            for k, v in (p.get("hw") or {}).items():
                acc["hw_" + k] += v
    return acc


def _derived(a, mpi=0.0, cuda=0.0):
    """shares of a time interval, for the main thread (run/wait/blocked) and the process (sys, cores busy)."""
    wall = a.get("wall", 0.0)
    if wall <= 0:
        return None
    cpu = a.get("utime", 0.0) + a.get("stime", 0.0)
    blocked = max(0.0, wall - a.get("run", 0.0) - a.get("wait", 0.0))
    d = {"wall": wall, "run": a.get("run", 0.0), "wait": a.get("wait", 0.0), "blocked": blocked,
         "blocked_out": max(0.0, blocked - mpi - cuda), "cpu": cpu, "stime": a.get("stime", 0.0),
         "sys_pct": 100.0 * a.get("stime", 0.0) / cpu if cpu > 0 else None, "cores": cpu / wall,
         "minflt": a.get("minflt", 0.0), "majflt": a.get("majflt", 0.0), "nivcsw": a.get("nivcsw", 0.0),
         "inblock": a.get("inblock", 0.0), "oublock": a.get("oublock", 0.0), "migr": a.get("migr", 0.0),
         "rss_max": a.get("rss_max", 0.0)}
    ins, cyc = a.get("hw_instructions", 0.0), a.get("hw_cycles", 0.0)
    d["ipc"] = ins / cyc if ins > 0 and cyc > 0 else None
    for k in ("llc_misses", "l1d_misses", "dtlb_misses"):
        v = a.get("hw_" + k)
        d[k + "_pki"] = 1000.0 * v / ins if v is not None and ins > 0 else None
    refs = a.get("hw_llc_refs")
    d["llc_miss_pct"] = 100.0 * a["hw_llc_misses"] / refs if refs and a.get("hw_llc_misses") is not None else None
    return d


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def analyze(A, M, ranks):
    """-> analysis dict C (also stored as A["cpumem"]); adds metrics to M."""
    have = [i for i, r in enumerate(ranks) if (r.get("cpumem") or {}).get("phases")]
    if not have:
        return None
    n = len(ranks)
    wall = A["wall"]
    C = {"ranks": have, "warnings": [], "phases": [], "ids": {}}
    cms = {i: ranks[i]["cpumem"] for i in have}
    C["runqueue"] = all(cms[i].get("runqueue") for i in have)
    hw_status = sorted({cms[i].get("hw", "") for i in have})
    C["hw_status"] = hw_status
    C["hw"] = any((p.get("hw") or {}) for i in have for p in cms[i]["phases"])
    if len(have) < n:
        C["warnings"].append("%d of %d ranks have no CPU/memory counters" % (n - len(have), n))
    if not C["runqueue"]:
        C["warnings"].append("the kernel does not report run-queue delay (schedstats) on some nodes: waiting for a CPU is "
                             "counted as blocked time there")
    if not C["hw"]:
        C["warnings"].append("hardware counters: " + "; ".join(s for s in hw_status if s) if any(hw_status) else "hardware counters: none")
    ids = C["ids"]
    add = lambda key, v, unit, lab, **kw: ids.__setitem__(key, M.add(key, v, unit, lab, **kw)) if v is not None else None

    # ---- whole run, per rank ----
    per_rank = {}
    for i in have:
        per_rank[i] = _derived(_sum_phases(cms[i], None), mpi=ranks[i]["mpi_total"])
    R = [per_rank[i] for i in have if per_rank[i]]
    C["per_rank"] = per_rank
    add("cpu.oncpu_frac", 100.0 * statistics.mean(d["run"] / d["wall"] for d in R), "%", "main thread on a CPU, share of rank time (mean over ranks)")
    if C["runqueue"]:
        add("cpu.runq_frac", 100.0 * statistics.mean(d["wait"] / d["wall"] for d in R), "%",
            "main thread ready but waiting for a CPU (run queue), share of rank time")
    add("cpu.blocked_frac", 100.0 * statistics.mean(d["blocked"] / d["wall"] for d in R), "%",
        "main thread off the CPU (sleeping or blocked, including blocking MPI waits), share of rank time")
    add("cpu.cores_busy", statistics.mean(d["cores"] for d in R), "", "CPU cores kept busy per rank (process CPU time / wall time)")
    tot_cpu = sum(d["cpu"] for d in R)
    if tot_cpu > 0:
        add("cpu.sys_frac", 100.0 * sum(d["stime"] for d in R) / tot_cpu, "%", "share of CPU time spent in the kernel (system time)")
    rank_secs = sum(d["wall"] for d in R)
    add("cpu.minflt_rate", sum(d["minflt"] for d in R) / rank_secs if rank_secs else None, "/s", "minor page faults per rank-second")
    add("cpu.majflt", sum(d["majflt"] for d in R), "", "major page faults (read from disk), all ranks")
    add("cpu.migr_rate", sum(d["migr"] for d in R) / rank_secs if rank_secs else None, "/s",
        "main-thread moves between CPU cores seen per rank-second")
    allowed = [cms[i].get("cpus_allowed", 0) for i in have]
    add("cpu.cpus_allowed", statistics.mean(allowed), "", "CPU cores each rank may run on (affinity), mean")
    omp = [int(cms[i]["omp_num_threads"]) for i in have if str(cms[i].get("omp_num_threads", "")).strip().isdigit()]
    C["omp"] = max(omp) if omp else None
    if C["omp"]:
        add("cpu.omp_threads", C["omp"], "", "OMP_NUM_THREADS")
    seen = [cms[i].get("cpus_seen", 0) for i in have]
    add("cpu.cpus_seen", max(seen) if seen else None, "", "distinct CPU cores the main thread was seen on (max over ranks)")
    # memory
    rss = [cms[i].get("maxrss", 0) for i in have]
    add("mem.maxrss_max", max(rss), "B", "peak resident memory of a rank (max)")
    add("mem.maxrss_mean", statistics.mean(rss), "B", "peak resident memory per rank (mean)")
    avail = [(100.0 * cms[i]["mem_avail_end"] / cms[i]["mem_total"], i) for i in have
             if cms[i].get("mem_total", 0) > 0 and cms[i].get("mem_avail_end", -1) >= 0]
    if avail:
        v, i = min(avail)
        add("mem.avail_min", v, "%", "node memory still available at the end (lowest node)", node=ranks[i]["host"])
    # hardware (main thread, all phases)
    if C["hw"]:
        tot = defaultdict(float)
        for i in have:
            a = _sum_phases(cms[i], None)
            for k in HW:
                tot["hw_" + k] += a.get("hw_" + k, 0.0)
        tot["wall"] = 1.0
        h = _derived(tot)
        add("hw.ipc", h["ipc"], "", "instructions per cycle (main threads, user space)")
        add("hw.llc_mpki", h["llc_misses_pki"], "", "last-level-cache misses per 1000 instructions")
        add("hw.llc_miss_pct", h["llc_miss_pct"], "%", "last-level-cache miss ratio")
        add("hw.l1d_mpki", h["l1d_misses_pki"], "", "L1 data-cache read misses per 1000 instructions")
        add("hw.dtlb_mpki", h["dtlb_misses_pki"], "", "dTLB read misses per 1000 instructions")

    # ---- cores shared between ranks on a node (affinity masks overlap) ----
    byhost = defaultdict(list)
    for i in have:
        byhost[ranks[i]["host"]].append(i)
    shared = []
    for host, rs in byhost.items():
        masks = {i: parse_cpus(cms[i].get("affinity")) for i in rs}
        for a_ in range(len(rs)):
            for b_ in range(a_ + 1, len(rs)):
                ov = masks[rs[a_]] & masks[rs[b_]]
                if ov and len(masks[rs[a_]]) < 4096:
                    shared.append((host, rs[a_], rs[b_], len(ov)))
    C["shared"] = shared
    C["unbound"] = sum(1 for i in have if cms[i].get("cpus_allowed", 0) > max(C["omp"] or 1, 1) * 2)
    if shared:
        add("cpu.shared_pairs", len(shared), "", "pairs of ranks on the same node whose allowed cores overlap")

    # ---- per phase ----
    for ph in A["phases"]:
        path = ph["path"]
        per = []
        for i in have:
            pid = next((p["id"] for p in ranks[i]["phases"] if p["path"] == path), None)
            if pid is None:
                continue
            a = _sum_phases(cms[i], {pid})
            idx = i
            d = _derived(a, mpi=ph["mpi"][idx], cuda=ph["cuda"][idx] if ph.get("cuda") else 0.0)
            if d:
                d["rank"] = i
                per.append(d)
        if not per:
            continue
        wmean = statistics.mean(d["wall"] for d in per)
        e = {"path": path, "ranks": per, "wall": wmean,
             "run": statistics.mean(d["run"] for d in per), "wait": statistics.mean(d["wait"] for d in per),
             "blocked": statistics.mean(d["blocked"] for d in per), "blocked_out": statistics.mean(d["blocked_out"] for d in per),
             "stime": statistics.mean(d["stime"] for d in per), "cpu": statistics.mean(d["cpu"] for d in per),
             "cores": statistics.mean(d["cores"] for d in per), "sys_pct": _mean(d["sys_pct"] for d in per),
             "minflt": sum(d["minflt"] for d in per), "majflt": sum(d["majflt"] for d in per),
             "inblock": sum(d["inblock"] for d in per), "oublock": sum(d["oublock"] for d in per),
             "migr": sum(d["migr"] for d in per), "ipc": _mean(d["ipc"] for d in per),
             "llc_mpki": _mean(d["llc_misses_pki"] for d in per), "l1d_mpki": _mean(d["l1d_misses_pki"] for d in per),
             "dtlb_mpki": _mean(d["dtlb_misses_pki"] for d in per), "comp": statistics.mean(ph["comp"])}
        worst = max(per, key=lambda d: d["wait"] / d["wall"])
        e["worst_wait_rank"], e["worst_wait_pct"] = worst["rank"], 100.0 * worst["wait"] / worst["wall"]
        C["phases"].append(e)
        if wmean < TH["phase_min"] * wall:
            continue
        key = "cph[%s]" % path
        pi = e["ids"] = {}
        padd = lambda f, v, unit, lab, **kw: pi.__setitem__(f, M.add(key + "." + f, v, unit, lab, phase=path, **kw)) if v is not None else None
        padd("oncpu", 100.0 * e["run"] / wmean, "%", "main thread on a CPU, share of phase time")
        if C["runqueue"]:
            padd("runq", 100.0 * e["wait"] / wmean, "%", "main thread waiting for a CPU (run queue), share of phase time")
            padd("runq_worst", e["worst_wait_pct"], "%", "run-queue share on the worst rank", rank=e["worst_wait_rank"],
                 node=ranks[e["worst_wait_rank"]]["host"])
            padd("runq_s", e["wait"], "s", "run-queue wait per rank (mean)")
        padd("blocked", 100.0 * e["blocked"] / wmean, "%", "main thread off the CPU, share of phase time")
        padd("blocked_out", 100.0 * e["blocked_out"] / wmean, "%", "main thread off the CPU outside MPI (and CUDA) calls, share of phase time")
        padd("blocked_out_s", e["blocked_out"], "s", "off-CPU time outside MPI per rank (mean)")
        padd("cores", e["cores"], "", "cores kept busy per rank")
        padd("sys", e["sys_pct"], "%", "share of CPU time in the kernel")
        padd("stime_s", e["stime"], "s", "kernel CPU time per rank (mean)")
        padd("minflt_rate", e["minflt"] / (wmean * len(per)), "/s", "minor page faults per rank-second")
        if e["majflt"]:
            padd("majflt", e["majflt"], "", "major page faults (all ranks)")
        if e["inblock"] or e["oublock"]:
            padd("blkio", e["inblock"] + e["oublock"], "", "block I/O operations (all ranks)")
        padd("migr_rate", e["migr"] / (wmean * len(per)), "/s", "main-thread core changes seen per rank-second")
        padd("ipc", e["ipc"], "", "instructions per cycle (main thread)")
        padd("llc_mpki", e["llc_mpki"], "", "last-level-cache misses per 1000 instructions")
        padd("l1d_mpki", e["l1d_mpki"], "", "L1D read misses per 1000 instructions")
        padd("dtlb_mpki", e["dtlb_mpki"], "", "dTLB misses per 1000 instructions")
    C["phases"].sort(key=lambda e: -e["wall"])
    C["chart"] = chart_data(C, ranks)
    return C


# ------------------------------------------------------------------------------------------------
def findings(C, A, M, F):
    """Appends CPU/memory findings to F (ids continue after the existing ones)."""
    wall = A["wall"]
    fmt = LA.fmt
    new = []

    def add(cat, impact_s, title, text, evidence, **kw):
        f = {"id": "", "category": cat, "impact_s": impact_s, "impact_pct": 100.0 * impact_s / wall if wall else 0.0,
             "title": title, "text": text, "evidence": [e for e in evidence if e]}
        f.update(kw)
        new.append(f)

    for e in C["phases"]:
        if "ids" not in e:
            continue
        i, p, w = e["ids"], e["path"], e["wall"]
        if C["runqueue"] and 100.0 * e["wait"] / w >= TH["runq"] and e["wait"] >= TH["impact_min"] * wall:
            add("cpu_runqueue", e["wait"], "CPU contention in phase '%s'" % p,
                "In '%s' the main thread of each rank waits %s of the time (%s per rank) for a free CPU core although it could run; "
                "worst rank %d (%s) %s. Another process, more threads than allowed cores, or ranks bound to the same cores "
                "take the CPU." % (p, fmt(100.0 * e["wait"] / w, "%"), fmt(e["wait"], "s"), e["worst_wait_rank"],
                                  M.get("cph[%s].runq_worst" % p)["node"], fmt(e["worst_wait_pct"], "%")),
                [i.get("runq"), i.get("runq_s"), i.get("runq_worst"), i.get("cores"), C["ids"].get("cpu.cpus_allowed"),
                 C["ids"].get("cpu.shared_pairs")], phase=p, shared=bool(C["shared"]))
        if 100.0 * e["blocked_out"] / w >= TH["blocked"] and e["blocked_out"] >= TH["impact_min"] * wall:
            add("cpu_blocked", e["blocked_out"], "Ranks sleep outside MPI in phase '%s'" % p,
                "In '%s' the main thread is off the CPU for %s of the time outside MPI%s calls (%s per rank): it waits for file "
                "I/O, pages read from disk, a lock or a sleeping wait.%s" % (
                    p, fmt(100.0 * e["blocked_out"] / w, "%"), "/CUDA" if A.get("gpu") else "", fmt(e["blocked_out"], "s"),
                    " There were %s major page faults and %s block I/O operations." % (fmt(e["majflt"]), fmt(e["inblock"] + e["oublock"]))
                    if (e["majflt"] or e["inblock"] or e["oublock"]) else ""),
                [i.get("blocked_out"), i.get("blocked_out_s"), i.get("majflt"), i.get("blkio")], phase=p)
        if e["sys_pct"] is not None and e["sys_pct"] >= TH["sys"] and e["stime"] >= TH["impact_min"] * wall:
            add("cpu_kernel", e["stime"], "Much CPU time in the kernel in phase '%s'" % p,
                "%s of the CPU time in '%s' is spent in the kernel (%s per rank), with %s minor page faults per rank-second: "
                "typically first-touch page faults from allocating memory in the loop, or system calls."
                % (fmt(e["sys_pct"], "%"), p, fmt(e["stime"], "s"), fmt(M.get("cph[%s].minflt_rate" % p)["value"])),
                [i.get("sys"), i.get("stime_s"), i.get("minflt_rate")], phase=p)
        # idle threads only where the main thread computes in user space (sleeping or kernel-heavy phases have their own findings)
        if (C["omp"] and C["omp"] > 1 and e["comp"] >= TH["impact_min"] * wall * 5 and e["run"] >= 0.5 * w
                and (e["sys_pct"] is None or e["sys_pct"] < TH["sys"])):
            ratio = e["cores"] / C["omp"]
            if ratio < TH["idle_threads"]:
                add("cpu_threads_idle", e["comp"] * (1 - ratio), "Threads mostly idle in phase '%s'" % p,
                    "Ranks keep %s of their %d OpenMP threads busy on average in '%s': serial sections, uneven work between threads, "
                    "or threads waiting at barriers." % (fmt(e["cores"]), C["omp"], p),
                    [i.get("cores"), C["ids"].get("cpu.omp_threads")], phase=p)
        if e["ipc"] is not None and e["comp"] >= TH["impact_min"] * wall * 5:
            if e["ipc"] < TH["ipc_low"] and (e["llc_mpki"] or 0) >= TH["llc_mpki"]:
                add("cpu_memory_bound", e["comp"], "Phase '%s' is memory-bound on the CPU" % p,
                    "The main thread retires %s instructions per cycle in '%s' with %s last-level-cache misses per 1000 instructions: "
                    "it mostly waits for main memory." % (fmt(e["ipc"]), p, fmt(e["llc_mpki"])),
                    [i.get("ipc"), i.get("llc_mpki"), i.get("l1d_mpki")], phase=p,
                    impact_note="phase with %s per rank in computation" % fmt(e["comp"], "s"))
            if (e["dtlb_mpki"] or 0) >= TH["dtlb_mpki"]:
                add("cpu_tlb", e["comp"], "Many TLB misses in phase '%s'" % p,
                    "'%s' has %s dTLB misses per 1000 instructions: accesses spread over more memory pages than the TLB covers."
                    % (p, fmt(e["dtlb_mpki"])), [i.get("dtlb_mpki"), i.get("ipc")], phase=p,
                    impact_note="phase with %s per rank in computation" % fmt(e["comp"], "s"))
    if C["shared"]:
        host, a_, b_, k = C["shared"][0]
        add("cpu_shared_cores", 0.0, "Ranks on a node may run on the same cores",
            "%d pair(s) of ranks on the same node have overlapping CPU affinity (e.g. ranks %d and %d on %s share %d core(s)), "
            "so their threads can compete for cores." % (len(C["shared"]), a_, b_, host, k),
            [C["ids"].get("cpu.shared_pairs"), C["ids"].get("cpu.cpus_allowed")], info=True)
    mr = M.get("cpu.migr_rate")
    if mr and mr["value"] >= TH["migr_per_s"] and C["unbound"]:
        add("cpu_unbound", 0.0, "Ranks are not bound to cores",
            "Ranks may run on %s cores each and their main threads moved between cores %s times per second (sampled at phase "
            "changes): caches and NUMA locality are lost on each move." % (fmt(M.get("cpu.cpus_allowed")["value"]), fmt(mr["value"])),
            [C["ids"].get("cpu.cpus_allowed"), mr["id"], C["ids"].get("cpu.cpus_seen")], info=True)
    av = M.get("mem.avail_min")
    if av and av["value"] < TH["mem_avail"]:
        add("mem_pressure", 0.0, "Node memory nearly full",
            "At the end only %s of node %s's memory was still available; the kernel may reclaim page cache or swap, and "
            "allocations can fail at larger scale." % (fmt(av["value"], "%"), av["node"]),
            [av["id"], C["ids"].get("mem.maxrss_max")], info=True)
    mx, mn = M.get("mem.maxrss_max"), M.get("mem.maxrss_mean")
    if mx and mn and mn["value"] > 0 and mx["value"] / mn["value"] >= TH["rss_imb"]:
        add("mem_imbalance", 0.0, "Memory use differs between ranks",
            "The largest rank holds %s at peak against %s on average: the data distribution is uneven, which often goes with "
            "uneven work." % (fmt(mx["value"], "B"), fmt(mn["value"], "B")), [mx["id"], mn["id"]], info=True)
    # waiting for a CPU is counted as computation by the MPI analysis: point its imbalance findings at the cause
    for f in new:
        if f["category"] == "cpu_runqueue":
            rel = [g["id"] for g in F if g.get("phase") == f["phase"] and "imbalance" in g.get("category", "")]
            if rel:
                f["text"] += " The computation time (and its imbalance) in %s includes this waiting." % ", ".join(rel)
    new.sort(key=lambda f: (f.get("info", False), -f["impact_s"]))
    base = len(F)
    for j, f in enumerate(new):
        f["id"] = "F%d" % (base + j + 1)
        f["suggestion"] = suggestion(f)
    F.extend(new)
    return new


def suggestion(f):
    c, p = f["category"], f.get("phase", "")
    if c == "cpu_runqueue":
        return ("Give each rank its own cores: bind ranks and threads (e.g. --cpu-bind / --depth with OMP_PLACES=cores, "
                "OMP_PROC_BIND=close), keep OMP_NUM_THREADS times ranks per node at or below the cores, leave a core for the "
                "OS (core specialization) and check for other processes on the nodes" +
                (" — ranks currently share cores" if f.get("shared") else "") + ".")
    if c == "cpu_blocked":
        return ("Find what '%s' waits for: overlap or batch file I/O (collective MPI-IO, node-local scratch), read input once "
                "before the loop, and avoid sleeping waits (sleep/usleep polling, condition variables)." % p)
    if c == "cpu_kernel":
        return ("Allocate and touch buffers once outside the loop (or use a pool allocator) in '%s'; large arrays benefit from "
                "huge pages (transparent huge pages or the site's hugepages module). If the faults are low, look for "
                "frequent system calls (small I/O writes, timers)." % p)
    if c == "cpu_threads_idle":
        return ("Parallelize the serial parts of '%s', balance the work between threads (schedule(dynamic) or guided for "
                "irregular loops) and merge parallel regions to avoid repeated fork/join and barriers." % p)
    if c == "cpu_memory_bound":
        return ("Improve data locality in '%s': block (tile) loops for the caches, use contiguous structure-of-arrays layouts, "
                "and place memory on the NUMA domain of the thread that uses it (first touch by that thread)." % p)
    if c == "cpu_tlb":
        return "Use huge pages for the large arrays of '%s', and traverse them in memory order." % p
    if c == "cpu_shared_cores":
        return "Bind each rank to its own set of cores (launcher binding options) and check the result with the launcher's verbose binding report."
    if c == "cpu_unbound":
        return "Bind ranks (and OpenMP threads) to cores with the launcher's CPU binding options and OMP_PLACES/OMP_PROC_BIND."
    if c == "mem_pressure":
        return "Use fewer ranks per node or more nodes, or reduce per-rank memory (duplicated buffers, ghost data)."
    if c == "mem_imbalance":
        return "Compare the data each rank holds; a weighted partitioning usually balances memory and work together."
    return ""


# ------------------------------------------------------------------------------------------------
def facts_block(C, M):
    def line(key):
        m = M.get(key)
        return "[%s] %s: %s" % (m["id"], m["label"], LA.fmt(m["value"], m["unit"])) if m else None

    out = ["CPU AND MEMORY (unprivileged counters; on-CPU, run-queue, off-CPU and hardware counters are for each rank's "
           "main thread, CPU time, page faults and memory for the whole process)"]
    for k in ("cpu.oncpu_frac", "cpu.runq_frac", "cpu.blocked_frac", "cpu.cores_busy", "cpu.cpus_allowed", "cpu.omp_threads",
              "cpu.sys_frac", "cpu.minflt_rate", "cpu.majflt", "cpu.migr_rate", "cpu.cpus_seen", "cpu.shared_pairs",
              "mem.maxrss_max", "mem.maxrss_mean", "mem.avail_min", "hw.ipc", "hw.llc_mpki", "hw.llc_miss_pct", "hw.l1d_mpki", "hw.dtlb_mpki"):
        if line(k):
            out.append("  " + line(k))
    for w in C["warnings"]:
        out.append("  note: " + w)
    out.append("  per phase (time shares are of the phase's exclusive time):")
    for e in [e for e in C["phases"] if "ids" in e][:TH["top"]]:
        fields = ("oncpu", "runq", "runq_worst", "blocked", "blocked_out", "cores", "sys", "minflt_rate", "majflt", "blkio",
                  "migr_rate", "ipc", "llc_mpki", "l1d_mpki", "dtlb_mpki")
        parts = [line("cph[%s].%s" % (e["path"], f)) for f in fields]
        out.append("    phase %s: %s" % (e["path"], "; ".join(x for x in parts if x)))
    return "\n".join(out)


def report_md(C, M):
    g = lambda k: LA.fmt(M.get(k)["value"], M.get(k)["unit"]) if M.get(k) else "n/a"
    out = ["", "## CPU and memory", "",
           "Main thread on a CPU %s of rank time, waiting for a CPU %s, off the CPU %s; %s cores busy per rank (%s allowed); "
           "kernel share of CPU time %s; peak memory per rank %s (max %s)." % (
               g("cpu.oncpu_frac"), g("cpu.runq_frac"), g("cpu.blocked_frac"), g("cpu.cores_busy"), g("cpu.cpus_allowed"),
               g("cpu.sys_frac"), g("mem.maxrss_mean"), g("mem.maxrss_max")), "",
           "| phase | on CPU | run queue | off CPU (outside MPI) | cores busy | kernel CPU | minor faults/s | IPC | LLC MPKI |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in [e for e in C["phases"] if "ids" in e][:TH["top"]]:
        k = "cph[%s]." % e["path"]
        out.append("| `%s` | %s | %s | %s (%s) | %s | %s | %s | %s | %s |" % (
            e["path"], g(k + "oncpu"), g(k + "runq"), g(k + "blocked"), g(k + "blocked_out"), g(k + "cores"), g(k + "sys"),
            g(k + "minflt_rate"), g(k + "ipc"), g(k + "llc_mpki")))
    if C["warnings"]:
        out += ["", "Notes:", ""] + ["- " + w for w in C["warnings"]]
    return "\n".join(out) + "\n"


def chart_data(C, ranks):
    ph = [{"label": e["path"], "run": 100.0 * e["run"] / e["wall"], "wait": 100.0 * e["wait"] / e["wall"],
           "blocked": 100.0 * e["blocked"] / e["wall"], "blocked_out": 100.0 * e["blocked_out"] / e["wall"],
           "cores": e["cores"], "sys": e["sys_pct"], "ipc": e["ipc"], "llc": e["llc_mpki"], "dtlb": e["dtlb_mpki"],
           "minflt": e["minflt"] / (e["wall"] * len(e["ranks"])), "wall": e["wall"]}
          for e in C["phases"] if "ids" in e][:TH["top"]]
    for x in ph:   # the three shares add up to the phase time: keep the sum at 100% for the chart's axis
        tot = x["run"] + x["wait"] + x["blocked"]
        if tot > 99.9:
            for k in ("run", "wait", "blocked"):
                x[k] *= 99.9 / tot
    rk = []
    for i, d in sorted(C["per_rank"].items()):
        if not d:
            continue
        cm = ranks[i]["cpumem"]
        rk.append({"label": str(i), "node": ranks[i]["host"], "wait": 100.0 * d["wait"] / d["wall"],
                   "blocked": 100.0 * d["blocked"] / d["wall"], "rss": cm.get("maxrss", 0), "cores": d["cores"],
                   "allowed": cm.get("cpus_allowed", 0), "affinity": cm.get("affinity", "")})
    return {"phases": ph, "ranks": rk, "runqueue": C["runqueue"], "hw": C["hw"], "warnings": C["warnings"]}
