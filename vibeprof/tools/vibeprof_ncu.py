#!/usr/bin/env python3
"""vibeprof GPU kernel analysis from NVIDIA Nsight Compute (ncu) reports.

    vibeprof_ncu.py PROFILE_DIR [--ncu-bin ncu]     # print the per-kernel summary and findings

PROFILE_DIR/ncu/ holds one report per profiled process (rank-NNNNNN.ncu-rep, written by
`vibeprof-srun --ncu`). Each report is exported once with
`ncu --import R --page raw --csv` to R.raw.csv (and the ncu rule results to R.rules.csv);
the CSV files are enough for the analysis, so a profile can be analyzed where ncu is not installed.

The analysis merges the reports of all ranks and GPUs: per kernel (all launches, ranks and GPUs)
and per GPU (rank, host, device). Every number gets an id in the shared metric registry, and the
findings use the same format as the MPI findings, so the facts sheet, the LLM interpretation and
its validation work unchanged. Only the Python standard library is needed.
"""
import argparse
import csv
import glob
import io
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vibeprof_analyze as LA  # noqa: E402

# ------------------------------------------------------------------------------------------------
# thresholds (percent values are % of peak as ncu reports them)
TH = {
    "share": 5.0,            # a kernel's share of profiled kernel time to get its own findings
    "sol_high": 60.0,        # SM or memory throughput above this: that unit limits the kernel
    "sol_low": 60.0,         # both below: latency-bound (neither unit busy), as in ncu's SpeedOfLight rule
    "waves": 1.0,            # fewer waves than this: the grid does not fill the GPU
    "occ_theoretical": 50.0, # theoretical occupancy below this: a launch limit caps the warps per SM
    "occ_gap": 0.70,         # achieved below this fraction of theoretical: warps finish unevenly / tail effects
    "sectors_per_req": 8.0,  # global load sectors per request (4 = fully coalesced 4-byte loads by a warp)
    "tiny_us": 10.0,         # mean kernel duration below this (microseconds) counts as a tiny kernel
    "tiny_share": 10.0,      # tiny kernels together above this share: launch overhead matters
    "tiny_launches": 20,
    "gpu_spread": 1.20,      # the same kernel's mean duration on the slowest GPU / mean over GPUs
    "gpu_spread_us": 20.0,   # ... only for kernels with at least this mean duration
    "top": 10,               # kernels with per-kernel metrics
}

# metric names (first one found is used)
MN = {
    "dur": ["gpu__time_duration.sum", "gpu__time_duration.avg"],
    "sm": ["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
    "mem": ["gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
            "gpu__memory_throughput.avg.pct_of_peak_sustained_elapsed"],
    "dram": ["dram__throughput.avg.pct_of_peak_sustained_elapsed", "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"],
    "l1": ["l1tex__throughput.avg.pct_of_peak_sustained_active"],
    "l2": ["lts__throughput.avg.pct_of_peak_sustained_elapsed"],
    "occ_a": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
    "occ_t": ["sm__maximum_warps_per_active_cycle_pct"],
    "regs": ["launch__registers_per_thread"],
    "block": ["launch__block_size"],
    "grid": ["launch__grid_size"],
    "waves": ["launch__waves_per_multiprocessor"],
    "smem_s": ["launch__shared_mem_per_block_static"],
    "smem_d": ["launch__shared_mem_per_block_dynamic"],
    "lim_regs": ["launch__occupancy_limit_registers"],
    "lim_smem": ["launch__occupancy_limit_shared_mem"],
    "lim_blocks": ["launch__occupancy_limit_blocks"],
    "lim_warps": ["launch__occupancy_limit_warps"],
    "sms": ["device__attribute_multiprocessor_count", "launch__sm_count"],
    "devname": ["device__attribute_display_name"],
    "l1hit": ["l1tex__t_sector_hit_rate.pct"],
    "l2hit": ["lts__t_sector_hit_rate.pct"],
    "ld_sec": ["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"],
    "ld_req": ["l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"],
    "dram_rd": ["dram__bytes_read.sum"],
    "dram_wr": ["dram__bytes_write.sum"],
    "nvl_rx": ["nvlrx__bytes.sum", "nvlrx__bytes"],
    "nvl_tx": ["nvltx__bytes.sum", "nvltx__bytes"],
    "cpi": ["smsp__average_warp_latency_per_inst_issued.ratio"],
}
STALL_RE = [re.compile(r"^smsp__average_warps_issue_stalled_(\w+?)_per_issue_active\.ratio$"),
            re.compile(r"^smsp__average_warp_latency_issue_stalled_(\w+?)\.ratio$"),
            re.compile(r"^smsp__pcsamp_warps_issue_stalled_(\w+)$")]
NOT_STALLS = {"selected", "not_selected"}   # issuing, or eligible but another warp was picked
STALL_TEXT = {
    "long_scoreboard": "waiting for global/local memory or texture loads (L1TEX)",
    "short_scoreboard": "waiting for shared memory or special math (MIO) results",
    "barrier": "waiting at block-wide barriers (__syncthreads)",
    "membar": "waiting at memory fences",
    "mio_throttle": "the shared-memory/special-math instruction queue is full",
    "lg_throttle": "the local/global memory instruction queue is full",
    "math_pipe_throttle": "the arithmetic pipelines are saturated",
    "tex_throttle": "the texture unit is saturated",
    "wait": "fixed-latency dependencies between instructions",
    "no_instruction": "no instruction fetched (instruction cache misses or branches)",
    "branch_resolving": "resolving branch targets (divergence)",
    "dispatch_stall": "the dispatcher could not issue",
    "drain": "draining memory stores at exit",
    "imc_miss": "constant cache misses",
    "sleeping": "warps sleeping (nanosleep / yield)",
    "misc": "miscellaneous reasons",
}
ID_COLS = ("ID", "Process ID", "Process Name", "Host Name", "Kernel Name", "Kernel Time", "Context", "Stream",
           "Device", "CC", "Block Size", "Grid Size")
TIME_UNITS = {"nsecond": 1e-9, "ns": 1e-9, "usecond": 1e-6, "us": 1e-6, "msecond": 1e-3, "ms": 1e-3, "second": 1.0, "s": 1.0}
BYTE_UNITS = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12, "KB": 1e3, "MB": 1e6, "GB": 1e9}


# ------------------------------------------------------------------------------------------------
# reports -> CSV
def ncu_dir(profile_dir):
    return os.path.join(profile_dir, "ncu")


def has_ncu(profile_dir):
    d = ncu_dir(profile_dir)
    return bool(glob.glob(os.path.join(d, "*.ncu-rep")) or glob.glob(os.path.join(d, "*.raw.csv")))


def _run(cmd):
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=1800)
        return r.returncode, r.stdout, r.stderr
    except (OSError, subprocess.SubprocessError) as e:
        return -1, "", str(e)


def export(profile_dir, ncu_bin="ncu", log=print):
    """Export every report that has no up-to-date CSV. Returns a list of warnings."""
    warn = []
    for rep in sorted(glob.glob(os.path.join(ncu_dir(profile_dir), "*.ncu-rep"))):
        base = rep[:-len(".ncu-rep")]
        raw, rules = base + ".raw.csv", base + ".rules.csv"
        if os.path.exists(raw) and os.path.getmtime(raw) >= os.path.getmtime(rep):
            continue
        log("vibeprof: exporting %s" % os.path.basename(rep))
        rc, out, err = 1, "", ""
        # newest options first; older ncu versions may not know --print-kernel-base / --print-fp
        for extra in (["--print-kernel-base", "function", "--print-fp"], ["--print-kernel-base", "function"], []):
            rc, out, err = _run([ncu_bin, "--import", rep, "--page", "raw", "--csv", "--print-units", "base"] + extra)
            if rc == 0 and out.strip():
                break
        if rc != 0 or not out.strip():
            warn.append("could not export %s with '%s --import' (%s); copy the .raw.csv files from a system with ncu, or set "
                        "--ncu-bin" % (os.path.basename(rep), ncu_bin, (err.strip().splitlines() or ["exit %d" % rc])[-1]))
            continue
        with open(raw, "w") as f:
            f.write(out)
        rc, out, _ = _run([ncu_bin, "--import", rep, "--page", "details", "--csv", "--print-units", "base",
                           "--print-kernel-base", "function"])
        if rc == 0 and out.strip():
            with open(rules, "w") as f:
                f.write(out)
    return warn


# ------------------------------------------------------------------------------------------------
# CSV parsing
def _num(s):
    if s is None:
        return None
    t = s.strip().replace(",", "")
    if t in ("", "n/a", "N/A", "nan"):
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _csv_rows(text):
    """ncu prints '==PROF==' / '==WARNING==' lines before the CSV in some versions: skip to the header."""
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith('"ID"') or l.startswith("ID,")), None)
    if start is None:
        return []
    return list(csv.reader(io.StringIO("\n".join(lines[start:]))))


def parse_raw(path):
    """-> list of launch records {"meta": {...}, "m": {metric: float or str}} (units applied: seconds, bytes)."""
    with open(path, errors="replace") as f:
        rows = _csv_rows(f.read())
    if len(rows) < 2:
        return []
    head = rows[0]
    units = rows[1] if rows[1] and not rows[1][0].strip() else [""] * len(head)
    data = rows[2:] if units is rows[1] else rows[1:]
    recs = []
    for r in data:
        if not r or not r[0].strip():
            continue
        meta, m = {}, {}
        for i, name in enumerate(head):
            v = r[i] if i < len(r) else ""
            if name in ID_COLS:
                meta[name] = v
                continue
            x = _num(v)
            u = units[i].strip() if i < len(units) else ""
            if x is None:
                if v.strip():
                    m[name] = v.strip()
                continue
            if u in TIME_UNITS:
                x *= TIME_UNITS[u]
            elif u in BYTE_UNITS:
                x *= BYTE_UNITS[u]
            m[name] = x
        recs.append({"meta": meta, "m": m})
    return recs


def parse_rules(path):
    """ncu rule results from the details page: [(kernel, rule, type, text, speedup)]."""
    if not os.path.exists(path):
        return []
    with open(path, errors="replace") as f:
        rows = _csv_rows(f.read())
    if len(rows) < 2:
        return []
    head = rows[0]
    col = lambda *names: next((head.index(n) for n in names if n in head), None)
    k, rn, rt, rd = col("Kernel Name"), col("Rule Name"), col("Rule Type"), col("Rule Description")
    sp = col("Estimated Speedup", "Estimated Speedup (%)")
    if None in (k, rn, rd):
        return []
    out, seen = [], set()
    for r in rows[1:]:
        if len(r) <= max(k, rn, rd) or not r[rn].strip() or not r[rd].strip():
            continue
        typ = r[rt].strip() if rt is not None and rt < len(r) else ""
        if typ and typ.upper() not in ("OPT", "WRN", "WARNING", "OPTIMIZATION"):
            continue
        key = (r[k], r[rn])
        if key in seen:
            continue
        seen.add(key)
        out.append((r[k], r[rn].strip(), typ, " ".join(r[rd].split()), _num(r[sp]) if sp is not None and sp < len(r) else None))
    return out


def _get(m, key):
    for name in MN[key]:
        if name in m:
            return m[name]
    return None


def _rank_of(path, i):
    mt = re.search(r"rank-0*(\d+)", os.path.basename(path))
    return int(mt.group(1)) if mt else i


def load(profile_dir):
    """-> (launches, rules, meta). launches: flat list of dicts, one per profiled kernel launch."""
    files = sorted(glob.glob(os.path.join(ncu_dir(profile_dir), "*.raw.csv")))
    launches, rules = [], []
    for i, path in enumerate(files):
        rank = _rank_of(path, i)
        for rec in parse_raw(path):
            meta, m = rec["meta"], rec["m"]
            dev = meta.get("Device", "").strip()
            if not dev:   # older/newer CSV layouts: device id metric, PCI bus, or the CUDA context (one per device and process)
                for key in ("launch__device_id", "device__attribute_device_id"):
                    if isinstance(m.get(key), float):
                        dev = str(int(m[key]))
                        break
            if not dev and isinstance(m.get("device__attribute_pci_bus_id"), float):
                dev = "bus %d" % int(m["device__attribute_pci_bus_id"])
            if not dev:
                dev = "ctx %s" % meta["Context"] if meta.get("Context", "").strip() else "?"
            name = meta.get("Kernel Name", "?").strip()
            stalls = {}
            for rx in STALL_RE:   # one metric family (ratios or PC samples), never mixed
                for key, v in m.items():
                    s = rx.match(key)
                    if s and isinstance(v, float) and not s.group(1).endswith("_not_issued"):
                        stalls[s.group(1)] = v
                if stalls:
                    break
            L = {"rank": rank, "host": meta.get("Host Name", "") or "?", "pid": meta.get("Process ID", ""), "device": dev,
                 "kernel": name, "stalls": stalls}
            for key in MN:
                v = _get(m, key)
                L[key] = v if (isinstance(v, float) or key == "devname") else None
            if L["dur"] is None and _num(meta.get("Kernel Time")) is not None:
                L["dur"] = _num(meta["Kernel Time"]) * 1e-9
            if L["dur"] is None:
                continue
            launches.append(L)
        rules += [(rank,) + r for r in parse_rules(path[:-len(".raw.csv")] + ".rules.csv")]
    return launches, rules, {"files": [os.path.basename(f) for f in files]}


# ------------------------------------------------------------------------------------------------
# analysis
def _wmean(items, key):
    """duration-weighted mean of a per-launch metric (None if never measured)."""
    num = den = 0.0
    for L in items:
        v = L.get(key)
        if isinstance(v, float):
            num += v * L["dur"]
            den += L["dur"]
    return num / den if den else None


def _short(name):
    return LA.short_sym(name) if hasattr(LA, "short_sym") else name


def bound_of(sm, mem):
    if sm is None or mem is None:
        return None
    if max(sm, mem) < TH["sol_low"]:
        return "latency"
    if mem >= TH["sol_high"] and mem >= sm:
        return "memory"
    if sm >= TH["sol_high"] and sm > mem:
        return "compute"
    return "balanced"


def analyze(launches, rules, M, meta=None):
    """Adds metrics to the registry M and returns the analysis dict K."""
    K = {"launches": len(launches), "warnings": [], "files": (meta or {}).get("files", [])}
    total = sum(L["dur"] for L in launches)
    procs = sorted({(L["rank"], L["host"], L["pid"]) for L in launches})
    gpus = sorted({(L["rank"], L["host"], L["device"]) for L in launches}, key=lambda g: (g[0], g[1], g[2]))
    hosts = sorted({L["host"] for L in launches})
    ids = K["ids"] = {}
    ids["procs"] = M.add("ncu.processes", len(procs), "", "processes profiled with Nsight Compute")
    ids["gpus"] = M.add("ncu.gpus", len(gpus), "", "GPUs with profiled kernels (rank, device pairs)")
    ids["nodes"] = M.add("ncu.nodes", len(hosts), "", "nodes with profiled kernels")
    ids["launches"] = M.add("ncu.launches", len(launches), "", "kernel launches profiled")
    ids["total"] = M.add("ncu.kernel_time", total, "s", "profiled kernel time (all launches, ranks and GPUs)")
    K["total"] = total
    devnames = sorted({L["devname"] for L in launches if isinstance(L.get("devname"), str)})
    K["devnames"] = devnames
    sms = [L["sms"] for L in launches if isinstance(L.get("sms"), float)]
    K["sms"] = int(max(sms)) if sms else None
    if K["sms"]:
        ids["sms"] = M.add("ncu.sm_count", K["sms"], "", "streaming multiprocessors (SMs) per GPU")
    for key, lab in (("sm", "SM (compute) throughput, % of peak"), ("mem", "memory throughput, % of peak"),
                     ("occ_a", "achieved occupancy, % of the warps an SM can hold")):
        v = _wmean(launches, key)
        if v is not None:
            ids["w_" + key] = M.add("ncu.%s_weighted" % key, v, "%", lab + " (mean over launches, weighted by duration)")

    # per kernel
    byk = defaultdict(list)
    for L in launches:
        byk[L["kernel"]].append(L)
    kernels = []
    for name, ls in byk.items():
        t = sum(L["dur"] for L in ls)
        k = {"name": name, "display": _short(name), "launches": len(ls), "time": t, "share": 100.0 * t / total if total else 0.0,
             "dur": t / len(ls), "ranks": sorted({L["rank"] for L in ls})}
        for key in ("sm", "mem", "dram", "l1", "l2", "occ_a", "occ_t", "regs", "block", "grid", "waves", "l1hit", "l2hit", "cpi"):
            k[key] = _wmean(ls, key)
        sm_ = [L["smem_s"] or 0.0 for L in ls if L["smem_s"] is not None or L["smem_d"] is not None]
        k["smem"] = max(((L["smem_s"] or 0.0) + (L["smem_d"] or 0.0)) for L in ls) if sm_ else None
        lims = {}
        for key, lab in (("lim_regs", "registers"), ("lim_smem", "shared memory"), ("lim_blocks", "blocks per SM"), ("lim_warps", "warps per SM")):
            v = [L[key] for L in ls if isinstance(L.get(key), float)]
            if v:
                lims[lab] = min(v)
        k["limiter"] = min(lims, key=lims.get) if lims else None
        k["limits"] = lims
        sec = sum(L["ld_sec"] or 0.0 for L in ls)
        req = sum(L["ld_req"] or 0.0 for L in ls)
        k["sec_per_req"] = sec / req if req else None
        rd = [L["dram_rd"] for L in ls if L["dram_rd"] is not None]
        k["dram_bytes"] = (sum(rd) + sum(L["dram_wr"] or 0.0 for L in ls)) if rd else None
        nv = [(L["nvl_rx"] or 0.0) + (L["nvl_tx"] or 0.0) for L in ls if L["nvl_rx"] is not None or L["nvl_tx"] is not None]
        k["nvlink_bytes"] = sum(nv) if nv else None
        st = defaultdict(float)
        den = 0.0
        for L in ls:
            if L["stalls"]:
                den += L["dur"]
                for s, v in L["stalls"].items():
                    st[s] += v * L["dur"]
        k["stalls"] = {s: v / den for s, v in st.items()} if den else {}
        real = {s: v for s, v in k["stalls"].items() if s not in NOT_STALLS and v > 0}
        k["stall_top"] = max(real, key=real.get) if real else None
        k["stall_share"] = 100.0 * real[k["stall_top"]] / sum(real.values()) if real else None
        k["bound"] = bound_of(k["sm"], k["mem"])
        # same kernel on different GPUs: mean duration per GPU
        per = defaultdict(list)
        for L in ls:
            per[(L["rank"], L["host"], L["device"])].append(L["dur"])
        k["per_gpu"] = {g: statistics.mean(v) for g, v in per.items()}
        kernels.append(k)
    kernels.sort(key=lambda k: -k["time"])
    # one display name per kernel (templates can collapse to the same short name)
    seen = defaultdict(int)
    for k in kernels:
        seen[k["display"]] += 1
        if seen[k["display"]] > 1:
            k["display"] = "%s#%d" % (k["display"], seen[k["display"]])
    K["kernels"] = kernels
    ids["kernels"] = M.add("ncu.kernels", len(kernels), "", "distinct kernels profiled")

    for k in kernels[:TH["top"]]:
        key = "nk[%s]" % k["display"]
        kid = k["ids"] = {}
        add = lambda f, v, unit, lab: kid.__setitem__(f, M.add(key + "." + f, v, unit, lab, kernel=k["display"])) if v is not None else None
        add("share", k["share"], "%", "share of profiled kernel time")
        add("time", k["time"], "s", "profiled time (all launches)")
        add("launches", k["launches"], "", "launches")
        add("dur", k["dur"], "s", "mean duration")
        add("sm", k["sm"], "%", "SM throughput")
        add("mem", k["mem"], "%", "memory throughput")
        add("dram", k["dram"], "%", "DRAM bandwidth")
        add("l1", k["l1"], "%", "L1 throughput")
        add("l2", k["l2"], "%", "L2 throughput")
        add("l1hit", k["l1hit"], "%", "L1 hit rate")
        add("l2hit", k["l2hit"], "%", "L2 hit rate")
        add("occ_a", k["occ_a"], "%", "achieved occupancy")
        add("occ_t", k["occ_t"], "%", "theoretical occupancy")
        add("regs", k["regs"], "", "registers/thread")
        add("block", k["block"], "", "threads/block")
        add("grid", k["grid"], "", "blocks")
        add("waves", k["waves"], "", "waves (blocks / blocks the GPU holds at once)")
        add("smem", k["smem"], "B", "shared memory per block")
        add("sec_per_req", k["sec_per_req"], "", "global load sectors per request (4 = coalesced)")
        add("dram_bytes", k["dram_bytes"], "B", "DRAM bytes")
        add("nvlink_bytes", k["nvlink_bytes"], "B", "NVLink bytes")
        if k["stall_top"]:
            kid["stall"] = M.add(key + ".stall_top", k["stall_share"], "%", "warp stall cycles from %s (%s)" % (
                k["stall_top"], STALL_TEXT.get(k["stall_top"], "see the Nsight Compute documentation")), kernel=k["display"], stall=k["stall_top"])
        if len(k["per_gpu"]) > 1:
            v = list(k["per_gpu"].values())
            g = max(k["per_gpu"], key=k["per_gpu"].get)
            kid["spread"] = M.add(key + ".gpu_spread", max(v) / statistics.mean(v), "x",
                                  "mean duration on the slowest GPU / mean over %d GPUs" % len(v), kernel=k["display"],
                                  rank=g[0], node=g[1], device=g[2])

    # per GPU (rank, host, device)
    G = []
    for g in gpus:
        ls = [L for L in launches if (L["rank"], L["host"], L["device"]) == g]
        t = sum(L["dur"] for L in ls)
        e = {"rank": g[0], "host": g[1], "device": g[2], "time": t, "launches": len(ls), "sm": _wmean(ls, "sm"), "mem": _wmean(ls, "mem"),
             "devname": next((L["devname"] for L in ls if isinstance(L.get("devname"), str)), "")}
        key = "ngpu[%d|%s|%s]" % g
        e["ids"] = {"time": M.add(key + ".time", t, "s", "profiled kernel time on this GPU", rank=g[0], node=g[1], device=g[2]),
                    "launches": M.add(key + ".launches", len(ls), "", "kernel launches profiled on this GPU", rank=g[0], node=g[1], device=g[2])}
        G.append(e)
    K["gpus"] = G

    # ncu's own rule results for the top kernels (text; numbers in them are allowed by the validator via the sheet)
    top_names = {k["name"]: k["display"] for k in kernels[:TH["top"]]}
    K["rules"] = []
    seen = set()
    for rank, kname, rule, typ, text, speedup in rules:
        if kname in top_names and (kname, rule) not in seen:
            seen.add((kname, rule))
            K["rules"].append({"kernel": top_names[kname], "rule": rule, "type": typ, "text": text[:400], "speedup": speedup})
    K["rules"].sort(key=lambda r: -(r["speedup"] or 0.0))
    return K


# ------------------------------------------------------------------------------------------------
# findings
def findings(K, M, F, n_procs=None):
    """Appends ncu findings to F (ids continue after the existing ones). Impact = share of profiled kernel time."""
    total = K["total"]
    nproc = max(1, n_procs or M.get("ncu.processes")["value"])
    new = []

    ORDER = {"ncu_latency": 0, "ncu_memory_bound": 0, "ncu_compute_bound": 0, "ncu_small_grid": 1, "ncu_occupancy_limit": 2,
             "ncu_occupancy_gap": 3, "ncu_uncoalesced": 4, "ncu_gpu_spread": 5, "ncu_tiny_kernels": 1}

    def add(cat, share, title, text, evidence, **kw):
        # impact = share of profiled kernel time of the kernel(s) concerned (not an estimate of the saving)
        f = {"id": "", "category": cat, "impact_s": total * share / 100.0 / nproc, "impact_pct": share, "basis": "kernel",
             "impact_note": ("%s of profiled kernel time" if cat == "ncu_tiny_kernels" else "kernel with %s of profiled kernel time")
             % LA.fmt(share, "%"), "title": title, "text": text, "evidence": [e for e in evidence if e], "order": ORDER.get(cat, 9)}
        f.update(kw)
        new.append(f)

    fmt = LA.fmt
    for k in K["kernels"][:TH["top"]]:
        if "ids" not in k or k["share"] < TH["share"]:
            continue
        i, d = k["ids"], k["display"]
        stall = (" The main warp stall reason (%s of stall cycles) is %s: %s." % (fmt(k["stall_share"], "%"), k["stall_top"],
                 STALL_TEXT.get(k["stall_top"], "see the Nsight Compute documentation")) if k["stall_top"] else "")
        if k["bound"] == "latency":
            add("ncu_latency", k["share"], "Kernel %s is latency-bound" % d,
                "Neither the SMs (%s of peak) nor memory (%s of peak) are busy in %s, which takes %s of profiled kernel time: "
                "warps wait more than they work.%s" % (fmt(k["sm"], "%"), fmt(k["mem"], "%"), d, fmt(k["share"], "%"), stall),
                [i.get("sm"), i.get("mem"), i.get("share"), i.get("stall"), i.get("occ_a")], kernel=d, stall=k["stall_top"])
        elif k["bound"] == "memory":
            add("ncu_memory_bound", k["share"], "Kernel %s is memory-bound" % d,
                "%s reaches %s of peak memory throughput (DRAM %s) against %s for the SMs; it takes %s of profiled kernel time.%s"
                % (d, fmt(k["mem"], "%"), fmt(k["dram"], "%"), fmt(k["sm"], "%"), fmt(k["share"], "%"), stall),
                [i.get("mem"), i.get("dram"), i.get("sm"), i.get("share"), i.get("l2hit"), i.get("stall")], kernel=d, stall=k["stall_top"])
        elif k["bound"] == "compute":
            add("ncu_compute_bound", k["share"], "Kernel %s is compute-bound" % d,
                "%s keeps the SMs at %s of peak (memory %s); it takes %s of profiled kernel time.%s"
                % (d, fmt(k["sm"], "%"), fmt(k["mem"], "%"), fmt(k["share"], "%"), stall),
                [i.get("sm"), i.get("mem"), i.get("share"), i.get("stall")], kernel=d, stall=k["stall_top"])
        if k["waves"] is not None and k["waves"] < TH["waves"]:
            add("ncu_small_grid", k["share"], "Kernel %s does not fill the GPU" % d,
                "%s launches %s blocks of %s threads, %s waves: some SMs%s get no work."
                % (d, fmt(k["grid"]), fmt(k["block"]), fmt(k["waves"]), " (of %d)" % K["sms"] if K["sms"] else ""),
                [i.get("grid"), i.get("block"), i.get("waves"), K["ids"].get("sms"), i.get("share")], kernel=d)
        if k["occ_t"] is not None and k["occ_t"] < TH["occ_theoretical"]:
            lim = k["limiter"]
            add("ncu_occupancy_limit", k["share"], "Kernel %s: occupancy capped at %s" % (d, fmt(k["occ_t"], "%")),
                "At most %s of the warps an SM can hold fit for %s%s (%s registers per thread, %s threads per block, %s shared memory per block); "
                "fewer warps hide less latency." % (fmt(k["occ_t"], "%"), d, ", limited by " + lim if lim else "", fmt(k["regs"]),
                                                     fmt(k["block"]), fmt(k["smem"], "B") if k["smem"] is not None else "n/a"),
                [i.get("occ_t"), i.get("occ_a"), i.get("regs"), i.get("block"), i.get("smem")], kernel=d, limiter=lim)
        elif k["occ_a"] is not None and k["occ_t"] and k["occ_a"] < TH["occ_gap"] * k["occ_t"]:
            add("ncu_occupancy_gap", k["share"], "Kernel %s: achieved occupancy well below theoretical" % d,
                "%s reaches %s occupancy against a theoretical %s: warps finish unevenly within blocks or the last wave "
                "leaves SMs idle." % (d, fmt(k["occ_a"], "%"), fmt(k["occ_t"], "%")),
                [i.get("occ_a"), i.get("occ_t"), i.get("waves")], kernel=d)
        if k["sec_per_req"] is not None and k["sec_per_req"] > TH["sectors_per_req"]:
            add("ncu_uncoalesced", k["share"], "Kernel %s: scattered global loads" % d,
                "Global loads in %s touch %s 32-byte sectors per request (4 for fully coalesced 4-byte loads by a warp): "
                "threads of a warp read scattered addresses." % (d, fmt(k["sec_per_req"])),
                [i.get("sec_per_req"), i.get("l1hit"), i.get("mem")], kernel=d)
        if "spread" in i:
            sp = M.get("nk[%s].gpu_spread" % d)
            if sp["value"] >= TH["gpu_spread"] and k["dur"] >= TH["gpu_spread_us"] * 1e-6:
                add("ncu_gpu_spread", k["share"], "Kernel %s is slower on one GPU" % d,
                    "%s takes %s the mean duration on rank %s's GPU %s (%s): uneven work per GPU, or that GPU reads more "
                    "remote (peer or host) memory or runs slower." % (d, fmt(sp["value"], "x"), sp["rank"], sp["device"], sp["node"]),
                    [sp["id"], i.get("dur")], kernel=d, rank=sp["rank"], node=sp["node"])
    tiny = [k for k in K["kernels"] if k["dur"] < TH["tiny_us"] * 1e-6]
    ts = sum(k["share"] for k in tiny)
    tl = sum(k["launches"] for k in tiny)
    if ts >= TH["tiny_share"] and tl >= TH["tiny_launches"]:
        tid = M.add("ncu.tiny_share", ts, "%", "share of profiled kernel time in kernels shorter than %g us" % TH["tiny_us"])
        tn = M.add("ncu.tiny_launches", tl, "", "launches of kernels shorter than %g us" % TH["tiny_us"])
        add("ncu_tiny_kernels", ts, "Many very short kernels",
            "%s launches of kernels shorter than %g us take %s of profiled kernel time; launch overhead and the ramp-up and "
            "tail of each kernel dominate at this size." % (fmt(tl), TH["tiny_us"], fmt(ts, "%")), [tid, tn])
    top = K["kernels"][0] if K["kernels"] else None
    add("ncu_summary", 0.0, "%s kernel launches of %s kernels profiled on %s GPU(s)" % (
        fmt(K["launches"]), fmt(len(K["kernels"])), fmt(M.get("ncu.gpus")["value"])),
        "Nsight Compute profiled %s launches in %s process(es)%s%s; the top kernel%s. Per-kernel metrics come from replaying "
        "each kernel with locked clocks, so durations are comparable between kernels, not with the run's timing."
        % (fmt(K["launches"]), fmt(M.get("ncu.processes")["value"]),
           " (ranks selected with --ncu-ranks: %s)" % K["ranks_spec"] if K.get("ranks_spec") else "",
           " (%s)" % ", ".join(K["devnames"]) if K["devnames"] else "",
           " is %s with %s of profiled kernel time" % (top["display"], fmt(top["share"], "%")) if top else ""),
        [K["ids"]["launches"], K["ids"]["procs"], K["ids"]["gpus"], K["ids"]["total"]] + ([top["ids"]["share"]] if top and "ids" in top else []),
        info=True)
    new.sort(key=lambda f: (f.get("info", False), -round(f["impact_pct"], 6), f["order"]))
    base = len(F)
    for j, f in enumerate(new):
        f["id"] = "F%d" % (base + j + 1)
        f["suggestion"] = suggestion(f)
    F.extend(new)
    return new


STALL_HINT = {
    "long_scoreboard": "improve locality of global loads (coalescing, reuse through shared memory or registers), and raise occupancy "
                       "or instruction-level parallelism to hide the latency; for buffers on peer GPUs (CUDA IPC/VMM), copy remote "
                       "data in bulk before the compute kernel instead of reading it element by element",
    "short_scoreboard": "reduce shared-memory bank conflicts (padding, different access stride) and special-function math",
    "barrier": "balance the work between the warps of a block and use fewer __syncthreads",
    "membar": "remove unneeded __threadfence calls and system-scope atomics (expensive across GPUs)",
    "mio_throttle": "use fewer shared-memory and atomic instructions (wider loads, warp shuffles, privatized counters)",
    "lg_throttle": "issue fewer, wider global memory instructions (vectorized loads such as float4) and avoid register spills to local memory",
    "math_pipe_throttle": "the arithmetic units are the limit: use Tensor Cores or lower precision where accuracy allows, or reduce the arithmetic",
    "wait": "increase instruction-level parallelism (independent operations per thread, loop unrolling)",
    "no_instruction": "reduce code size in hot loops (less unrolling or inlining) and divergent branches",
    "branch_resolving": "reduce divergent branches within warps",
    "imc_miss": "keep constant-memory accesses uniform across a warp",
    "tex_throttle": "use fewer texture fetches or plain global loads",
}


def suggestion(f):
    c, d = f["category"], f.get("kernel", "the kernel")
    hint = STALL_HINT.get(f.get("stall") or "", "")
    if c == "ncu_latency":
        return ("Expose more parallelism in %s: more independent work per thread and more warps per SM%s. Open the report in Nsight "
                "Compute (Source page) to see which instructions stall." % (d, "; " + hint if hint else ""))
    if c == "ncu_memory_bound":
        return ("Reduce the bytes %s moves: reuse data through shared memory or registers (tiling), use smaller types, fuse it with "
                "neighboring kernels that read the same arrays%s." % (d, "; " + hint if hint else ""))
    if c == "ncu_compute_bound":
        return ("%s is near the arithmetic limit: use Tensor Cores or lower precision where accuracy allows, remove redundant "
                "arithmetic, or overlap it with memory-bound work on another stream%s." % (d, "; " + hint if hint and f.get("stall") != "math_pipe_throttle" else ""))
    if c == "ncu_small_grid":
        return ("Give %s more blocks (smaller blocks, more work items per launch, or batch several launches into one), or run "
                "independent kernels concurrently on separate streams." % d)
    if c == "ncu_occupancy_limit":
        lim = f.get("limiter") or ""
        if "register" in lim:
            return "Reduce register use in %s (__launch_bounds__, -maxrregcount, fewer live variables) to fit more warps per SM." % d
        if "shared" in lim:
            return "Use less shared memory per block in %s, or smaller blocks, so more blocks fit on an SM." % d
        if "block" in lim:
            return "Use larger blocks in %s (e.g. 128-256 threads): the per-SM block limit is reached before the warp limit." % d
        return "Adjust the launch configuration of %s (block size, registers, shared memory) to fit more warps per SM." % d
    if c == "ncu_occupancy_gap":
        return ("Balance the work between threads and blocks in %s (avoid long-running outlier blocks), and use a grid that is a "
                "multiple of the blocks the GPU holds at once to avoid a partial last wave." % d)
    if c == "ncu_uncoalesced":
        return ("Make consecutive threads of a warp read consecutive addresses in %s: structure-of-arrays layout, transposing through "
                "shared memory, or sorting the indices of indirect accesses." % d)
    if c == "ncu_gpu_spread":
        return ("Compare the work each GPU gets in %s; with CUDA IPC/VMM peer buffers, check how much of the input lives on other "
                "GPUs and the NVLink path between them (nvidia-smi topo -m)." % d)
    if c == "ncu_tiny_kernels":
        return "Fuse the short kernels, give each launch more work, or capture the launch sequence in a CUDA graph."
    if c == "ncu_summary":
        return ("Open the .ncu-rep files in Nsight Compute for source-level detail; profile more kernel launches or other ranks "
                "with --ncu-count / --ncu-ranks if the top kernels are not representative.")
    return ""


# ------------------------------------------------------------------------------------------------
# text outputs
def facts_block(K, M):
    def line(key):
        m = M.get(key)
        return "[%s] %s: %s" % (m["id"], m["label"], LA.fmt(m["value"], m["unit"])) if m else None

    out = ["GPU KERNELS (NVIDIA Nsight Compute, a separate run under the profiler: each kernel is replayed with locked "
           "clocks, so durations compare kernels with each other, not with the run's timing; % values are % of the GPU's peak)"]
    for key in ("ncu.processes", "ncu.nodes", "ncu.gpus", "ncu.sm_count", "ncu.launches", "ncu.kernels", "ncu.kernel_time",
                "ncu.sm_weighted", "ncu.mem_weighted", "ncu.occ_a_weighted", "ncu.tiny_share", "ncu.tiny_launches"):
        if line(key):
            out.append("  " + line(key))
    if K["devnames"]:
        out.append("  GPU model: %s" % ", ".join(K["devnames"]))
    out.append("  top kernels by profiled time:")
    for n, k in enumerate(K["kernels"][:TH["top"]]):
        if "ids" not in k:
            continue
        # the metrics that explain this kernel; cache detail only for memory-bound ones, and less for the minor kernels
        fields = ["share", "launches", "dur", "sm", "mem", "dram", "occ_a", "occ_t", "regs", "block", "grid", "waves", "stall_top",
                  "sec_per_req", "nvlink_bytes", "gpu_spread"]
        if k["bound"] == "memory":
            fields += ["l1", "l2", "l1hit", "l2hit", "dram_bytes"]
        if k["limiter"] == "shared memory":
            fields.append("smem")
        if n >= 6 or k["share"] < 1.0:
            fields = ["share", "launches", "dur", "sm", "mem", "occ_a", "waves"]
        parts = [line("nk[%s].%s" % (k["display"], f)) for f in fields]
        bound = {"latency": "latency-bound (SM and memory both below %g%%)" % TH["sol_low"], "memory": "memory-bound",
                 "compute": "compute-bound", "balanced": "SM and memory both moderately busy"}.get(k["bound"], "")
        out.append("    kernel %s%s: %s" % (k["display"], " [%s]" % bound if bound else "", "; ".join(p for p in parts if p)))
    if len(K["gpus"]) > 1:
        out.append("  per GPU (rank, node, device):")
        for g in K["gpus"][:32]:
            out.append("    rank %d %s GPU %s: %s; %s" % (g["rank"], g["host"], g["device"], line("ngpu[%d|%s|%s].time" % (g["rank"], g["host"], g["device"])),
                                                       line("ngpu[%d|%s|%s].launches" % (g["rank"], g["host"], g["device"]))))
    if K["rules"]:
        out.append("  Nsight Compute rule results (its own guidance, verbatim):")
        for r in K["rules"][:8]:
            out.append("    %s / %s: %s" % (r["kernel"], r["rule"], r["text"]))
    return "\n".join(out)


def report_md(K, M):
    g = lambda key: LA.fmt(M.get(key)["value"], M.get(key)["unit"]) if M.get(key) else ""
    out = ["", "## GPU kernels (Nsight Compute)", "",
           "%s launches of %s kernels profiled in %s process(es) on %s GPU(s)%s; profiled kernel time %s. Durations come from "
           "replay with locked clocks." % (g("ncu.launches"), g("ncu.kernels"), g("ncu.processes"), g("ncu.gpus"),
                                           " (%s)" % ", ".join(K["devnames"]) if K["devnames"] else "", g("ncu.kernel_time")), "",
           "| kernel | share | launches | mean duration | SM % | memory % | DRAM % | achieved / theoretical occupancy | waves | top stall |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for k in K["kernels"][:TH["top"]]:
        if "ids" not in k:
            continue
        p = "nk[%s]." % k["display"]
        out.append("| `%s` | %s | %s | %s | %s | %s | %s | %s / %s | %s | %s |" % (
            k["display"], g(p + "share"), g(p + "launches"), g(p + "dur"), g(p + "sm"), g(p + "mem"), g(p + "dram"),
            g(p + "occ_a"), g(p + "occ_t"), g(p + "waves"), k["stall_top"] or ""))
    if len(K["gpus"]) > 1:
        out += ["", "| rank | node | GPU | profiled kernel time | launches | SM % | memory % |", "|---:|---|---|---:|---:|---:|---:|"]
        for e in K["gpus"]:
            out.append("| %d | %s | %s | %s | %d | %s | %s |" % (e["rank"], e["host"], e["device"], LA.fmt(e["time"], "s"), e["launches"],
                                                              LA.fmt(e["sm"], "%"), LA.fmt(e["mem"], "%")))
    if K["rules"]:
        out += ["", "Nsight Compute rule results:", ""] + ["- `%s` · %s: %s" % (r["kernel"], r["rule"], r["text"]) for r in K["rules"][:8]]
    if K["warnings"]:
        out += ["", "Notes:", ""] + ["- " + w for w in K["warnings"]]
    return "\n".join(out) + "\n"


def chart_data(K):
    ks = [{"label": k["display"], "share": k["share"], "time": k["time"], "dur": k["dur"], "launches": k["launches"],
           "sm": k["sm"], "mem": k["mem"], "dram": k["dram"], "occ_a": k["occ_a"], "occ_t": k["occ_t"], "waves": k["waves"],
           "regs": k["regs"], "block": k["block"], "grid": k["grid"], "bound": k["bound"] or "", "stall": k["stall_top"] or "",
           "stalls": sorted(([s, v] for s, v in k["stalls"].items() if s not in NOT_STALLS and v > 0), key=lambda x: -x[1])[:8]}
          for k in K["kernels"][:TH["top"]]]
    gs = [{"label": "r%d · %s · GPU %s" % (e["rank"], e["host"], e["device"]), "short": "r%d:%s" % (e["rank"], e["device"]),
           "time": e["time"], "launches": e["launches"],
           "sm": e["sm"], "mem": e["mem"], "name": e["devname"]} for e in K["gpus"]]
    return {"kernels": ks, "gpus": gs, "rules": K["rules"][:12], "devnames": K["devnames"], "sol": TH["sol_high"]}


# ------------------------------------------------------------------------------------------------
# GPU-only report (profile with ncu reports but no MPI rank profiles)
SYSTEM = ("You are an expert GPU performance engineer. You explain NVIDIA Nsight Compute kernel metrics to the scientists who "
          "wrote the application. You are precise, concise and never invent measurements.")

INSTRUCTIONS = """Write a GPU kernel performance report for this run, based only on the facts below.

Rules:
- Every number you mention must come from the facts and must be followed by its id in brackets, e.g. "41.2% [M7]".
- Refer to findings by id, e.g. [F2]. You may merge findings that describe the same cause, and say so.
- Do not invent numbers, kernels, ranks or GPUs. If the data cannot answer something, say so.
- Focus on the kernels with the largest share of profiled kernel time; explain what limits each one (compute, memory,
  latency, occupancy, launch configuration) and how to change the code.

Format (Markdown):
## Summary
Two or three sentences: what limits the GPU work and what matters most.
## Top issues
A numbered list, most important first. For each: what happens, evidence with ids, the likely cause, and one concrete code change or experiment.
## What looks healthy
One or two bullets.
## Caveats
One or two bullets about the limits of this data (replayed kernels, locked clocks, which ranks and launches were profiled).

FACTS
"""


def gpu_only_A(K, M, run_meta):
    """Stand-in for the MPI analysis dict where code only needs these fields."""
    return {"n_ranks": int(M.get("ncu.processes")["value"]), "run": {"cmdline": run_meta.get("cmdline", ""), "exe": run_meta.get("exe", ""),
            "mpi_library": ""}, "ncu": K, "mpi": False, "ncu_ranks": run_meta.get("ranks", "")}


def facts_sheet(K, M, F, run_meta):
    out = ["RUN", "  program: %s" % (run_meta.get("cmdline") or run_meta.get("exe") or "?")]
    if run_meta.get("ncu_options"):
        out.append("  profiled with: ncu %s (ranks: %s)" % (run_meta["ncu_options"], run_meta.get("ranks", "?")))
    out.append(facts_block(K, M))
    out.append("CANDIDATE FINDINGS (rule-based; impact = share of profiled kernel time)")
    for f in F:
        out.append("  [%s] %s%s. %s Evidence: %s. Suggested next step: %s" % (
            f["id"], f["title"], "" if f.get("info") else " (%s)" % f["impact_note"],
            f["text"], ", ".join(f["evidence"]), f.get("suggestion", "")))
    return "\n".join(out)


def build_prompts(sheet, brief=False, questions=None, max_tokens=900):
    questions = [q for q in (questions or []) if q.strip()]
    extra = 150 * len(questions)
    if brief:
        instr = LA.BRIEF_INSTRUCTIONS.replace("performance brief", "GPU kernel performance brief")
        if questions:
            instr = instr.replace("(at most 200 words)", "(at most %d words)" % (200 + 80 * len(questions)))
        r = {"id": "brief", "max_tokens": min(max_tokens, 400) + extra}
    else:
        instr = INSTRUCTIONS
        r = {"id": "report", "max_tokens": max_tokens + extra}
    r["messages"] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": LA.with_questions(instr, questions) + sheet}]
    return [r]


def brief_report(K, M, F, run_meta, top=3):
    g = lambda key: LA.fmt(M.get(key)["value"], M.get(key)["unit"])
    causes = [f for f in F if not f.get("info")]
    out = ["# GPU kernel brief (Nsight Compute)", "", "`%s`" % (run_meta.get("cmdline") or run_meta.get("exe") or "?"), ""]
    if K["kernels"]:
        k = K["kernels"][0]
        v = ("%s launches of %s kernels profiled on %s GPU(s). The top kernel, %s, takes %s of profiled kernel time%s."
             % (g("ncu.launches"), g("ncu.kernels"), g("ncu.gpus"), k["display"], LA.fmt(k["share"], "%"),
                " and is %s-bound" % k["bound"] if k["bound"] in ("latency", "memory", "compute") else ""))
    else:
        v = "No kernel launches were profiled."
    out += ["**Verdict:** " + v, ""]
    # one issue per kernel first (the most important finding of each), then the rest
    picked, kernels = [], set()
    for f in causes:
        if f.get("kernel") not in kernels:
            picked.append(f)
            kernels.add(f.get("kernel"))
    picked += [f for f in causes if f not in picked]
    if picked:
        out += ["**Top issues:**", ""]
        for i, f in enumerate(picked[:top], 1):
            out.append("%d. **%s** (%s, %s). %s" % (i, f["title"], f["id"], f["impact_note"], f["text"]))
            out.append("   *Suggestion:* " + f["suggestion"])
        out.append("")
    return "\n".join(out)


def deterministic_report(K, M, F, run_meta):
    out = ["# vibeprof GPU kernel report (deterministic)", "", "**Program:** `%s`  " % (run_meta.get("cmdline") or run_meta.get("exe") or "?")]
    if run_meta.get("ncu_options"):
        out.append("**Profiled with:** `ncu %s` (ranks: %s)" % (run_meta["ncu_options"], run_meta.get("ranks", "?")))
    out += ["", "## Findings", ""]
    for f in F:
        out.append("- **%s** (%s%s): %s" % (f["title"], f["id"], "" if f.get("info") else ", " + f["impact_note"], f["text"]))
        if f.get("suggestion"):
            out.append("  *Suggestion:* " + f["suggestion"])
    return "\n".join(out) + "\n" + report_md(K, M)


def run_meta(profile_dir):
    import json
    p = os.path.join(ncu_dir(profile_dir), "run.json")
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile_dir")
    ap.add_argument("--ncu-bin", default=os.environ.get("VIBEPROF_NCU", "ncu"))
    a = ap.parse_args()
    for w in export(a.profile_dir, a.ncu_bin):
        print("vibeprof: " + w, file=sys.stderr)
    launches, rules, meta = load(a.profile_dir)
    if not launches:
        sys.exit("no profiled kernel launches in %s" % ncu_dir(a.profile_dir))
    M = LA.Metrics()
    K = analyze(launches, rules, M, meta)
    F = []
    findings(K, M, F)
    print(deterministic_report(K, M, F, run_meta(a.profile_dir)))


if __name__ == "__main__":
    main()
