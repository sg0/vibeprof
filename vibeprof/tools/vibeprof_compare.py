#!/usr/bin/env python3
"""Compare two vibeprof profiles of the same application: what changed, why, and what to do next.

    vibeprof_compare.py BASELINE NEW [-o OUT] [--brief] [--model M.gguf] [--ask "..."] [LLM options]

Both profiles are analyzed exactly as vibeprof_report.py analyzes one (MPI rank profiles, CPU/memory counters,
GPU and Nsight Compute data). The comparison then
  - lists configuration differences (ranks, nodes, program line, MPI library) that make the runs unequal,
  - matches metrics by name and computes the change of each (relative, or in percentage points for shares),
  - splits the wall-time change into per-phase changes of computation, MPI time and waiting,
  - matches the findings of both runs: resolved, new, and still present (with the change of their impact).
Every number gets an id in a comparison registry (M#), every comparison finding an id (F#), so an LLM brief
(--model, as for a single profile) can be validated the same way. Outputs (default NEW/analysis/compare-<BASELINE>):
compare.md, compare.html, compare-facts.txt, compare.json.
"""
import argparse
import html
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vibeprof_analyze as LA  # noqa: E402
import vibeprof_model  # noqa: E402
import vibeprof_plot as LP  # noqa: E402
import vibeprof_report as RP  # noqa: E402

TH = {
    "rel": 5.0,          # a metric is listed if it changed by at least this many percent ...
    "pp": 1.0,           # ... or, for shares (%), by at least this many percentage points
    "phase_share": 5.0,  # phases (operations, kernels) above this share in either run are compared in detail
    "phase_wall": 2.0,   # ... and phases whose time changed by at least this % of the baseline wall time
    "lines": 70,         # at most this many changed metrics in the facts sheet
}
PHASE_FIELDS = ("time_incl_mean", "comp_mean", "mpi_mean", "wait_mean", "imbalance", "share", "cuda_mean",
                "gpu_busy_mean", "gpu_idle_frac")
OP_FIELDS = ("time_mean", "calls", "per_call", "share")
CPH_FIELDS = ("oncpu", "runq", "blocked_out", "sys", "ipc", "llc_mpki")
NK_FIELDS = ("share", "dur", "sm", "mem", "occ_a", "launches")


def _num(m):
    return m is not None and isinstance(m.get("value"), (int, float)) and not isinstance(m.get("value"), bool)


def _entity(key):
    """'phase[step/halo].comp_mean' -> ('phase', 'step/halo', 'comp_mean'); 'run.wall' -> ('run', '', 'wall')"""
    if "[" in key and "]." in key:
        kind, rest = key.split("[", 1)
        name, field = rest.rsplit("].", 1)
        return kind, name, field
    kind, _, field = key.partition(".")
    return kind, "", field


def change(mb, mn):
    """(value, unit) of the change: percentage points for shares, else relative %."""
    vb, vn = float(mb["value"]), float(mn["value"])
    if mb["unit"] == "%":
        return vn - vb, "pp"
    if vb == 0:
        return (None, "%") if vn != 0 else (0.0, "%")
    return 100.0 * (vn - vb) / abs(vb), "%"


def significant(mb, mn):
    c, u = change(mb, mn)
    if c is None:
        return True
    return abs(c) >= (TH["pp"] if u == "pp" else TH["rel"])


def fmt_change(c, u):
    if c is None:
        return "new (baseline 0)"
    return ("%+.1f pp" % c) if u == "pp" else ("%+.1f%%" % c)


def select(Pb, Pn):
    """Keys of the metrics to compare, in display order."""
    Mb, Mn = Pb["M"], Pn["M"]
    common = [m["key"] for m in Mn.items if _num(m) and _num(Mb.get(m["key"]))]
    by = {}
    for k in common:
        by.setdefault(_entity(k)[0], []).append(k)
    out = []
    # run-level quantities (no entity name): always, if they changed or are headline numbers
    for k in common:
        kind, name, field = _entity(k)
        if not name and (kind == "run" or significant(Mb.get(k), Mn.get(k))):
            out.append(k)
    wall = Mb.get("run.wall")["value"] if Mb.get("run.wall") else None

    def big(kind, name, share_field="share"):
        sb, sn = Mb.get("%s[%s].%s" % (kind, name, share_field)), Mn.get("%s[%s].%s" % (kind, name, share_field))
        return any(m and m["value"] >= TH["phase_share"] for m in (sb, sn))

    phases = []
    for k in by.get("phase", []):
        _, name, field = _entity(k)
        if field != "time_incl_mean" or name in phases:
            continue
        d = abs(Mn.get(k)["value"] - Mb.get(k)["value"])
        if big("phase", name) or (wall and d >= TH["phase_wall"] / 100.0 * wall):
            phases.append(name)
    for name in phases:
        for f in PHASE_FIELDS:
            k = "phase[%s].%s" % (name, f)
            if k in Mn.by_key and _num(Mb.get(k)) and (f in ("time_incl_mean", "comp_mean", "mpi_mean") or significant(Mb.get(k), Mn.get(k))):
                out.append(k)
        for f in CPH_FIELDS:
            k = "cph[%s].%s" % (name, f)
            if k in Mn.by_key and _num(Mb.get(k)) and significant(Mb.get(k), Mn.get(k)):
                out.append(k)
    for kind, fields in (("op", OP_FIELDS), ("nk", NK_FIELDS)):
        names = []
        for k in by.get(kind, []):
            _, name, _ = _entity(k)
            if name not in names and big(kind, name):
                names.append(name)
        for name in names:
            for f in fields:
                k = "%s[%s].%s" % (kind, name, f)
                if k in Mn.by_key and _num(Mb.get(k)) and significant(Mb.get(k), Mn.get(k)):
                    out.append(k)
    seen, res = set(), []
    for k in out:
        if k not in seen:
            seen.add(k)
            res.append(k)
    return res[:TH["lines"]], phases


def phase_set(P, kind="phase"):
    return {_entity(m["key"])[1]: m for m in P["M"].items if m["key"].startswith(kind + "[") and m["key"].endswith(".time_incl_mean")}


def finding_key(f):
    return (f["category"], f.get("phase") or "", f.get("op") or "", f.get("kernel") or "")


KIND = {"phase": "phase", "cph": "phase (CPU)", "op": "MPI", "nk": "kernel", "ngpu": "GPU", "node": "node"}


def scope(r):
    return "%s %s: " % (KIND.get(r["kind"], r["kind"]), r["name"]) if r["name"] else ""


def impact_text(f):
    if f.get("info"):
        return "note"
    if f.get("impact_note"):
        return f["impact_note"]
    return "%s per rank, %s of wall" % (LA.fmt(f["impact_s"], "s"), LA.fmt(f["impact_pct"], "%"))


# ------------------------------------------------------------------------------------------------
def compare(Pb, Pn, label_b, label_n, meta_b, meta_n):
    """-> (C registry, F comparison findings, report dict)"""
    C = LA.Metrics()
    Mb, Mn = Pb["M"], Pn["M"]
    keys, phases = select(Pb, Pn)
    rows = []
    for k in keys:
        mb, mn = Mb.get(k), Mn.get(k)
        c, u = change(mb, mn)
        kind, name, field = _entity(k)
        ctx = {"entity": kind, "name": name} if name else {}
        ib = C.add("base." + k, mb["value"], mb["unit"], mb["label"] + " (" + label_b + ")", **ctx)
        inn = C.add("new." + k, mn["value"], mn["unit"], mn["label"] + " (" + label_n + ")", **ctx)
        ic = C.add("chg." + k, c, u, "change of " + mb["label"], **ctx) if c is not None else None
        rows.append({"key": k, "kind": kind, "name": name, "field": field, "label": mb["label"], "unit": mb["unit"],
                     "base": mb["value"], "new": mn["value"], "chg": c, "chg_unit": u, "ids": (ib, inn, ic)})

    # configuration
    cfg = []
    for k, lab in (("run.ranks", "MPI ranks"), ("run.nodes", "nodes"), ("ncu.processes", "processes profiled with Nsight Compute"),
                   ("cpu.omp_threads", "OMP_NUM_THREADS")):
        mb, mn = Mb.get(k), Mn.get(k)
        if mb and mn and mb["value"] != mn["value"]:
            cfg.append((lab, LA.fmt(mb["value"]), LA.fmt(mn["value"])))
        elif bool(mb) != bool(mn):
            cfg.append((lab, LA.fmt(mb["value"]) if mb else "not measured", LA.fmt(mn["value"]) if mn else "not measured"))
    for lab, vb, vn in (("program", meta_b["program"], meta_n["program"]), ("MPI library", meta_b["mpi"], meta_n["mpi"]),
                        ("data collected", meta_b["layers"], meta_n["layers"])):
        if vb != vn:
            cfg.append((lab, vb or "n/a", vn or "n/a"))

    # findings: resolved / new / still present
    F = []

    def addf(cat, impact, title, text, evidence, **kw):
        f = {"id": "", "category": cat, "impact_s": impact, "title": title, "text": text, "evidence": [e for e in evidence if e]}
        f.update(kw)
        F.append(f)

    wall_b, wall_n = Mb.get("run.wall"), Mn.get("run.wall")
    head = None
    if wall_b and wall_n:
        r = next(x for x in rows if x["key"] == "run.wall")
        faster = r["new"] < r["base"]
        head = {"faster": faster, "row": r}
    # per-phase decomposition of the change
    for name in phases:
        rt = next((x for x in rows if x["key"] == "phase[%s].time_incl_mean" % name), None)
        if not rt:
            continue
        parts = []
        for f, lab in (("comp_mean", "computation"), ("mpi_mean", "MPI"), ("wait_mean", "waiting"), ("cuda_mean", "CUDA calls")):
            rr = next((x for x in rows if x["key"] == "phase[%s].%s" % (name, f)), None)
            # leave out components that are negligible in both runs (under 1% of the phase time)
            if rr and max(abs(rr["base"]), abs(rr["new"])) >= 0.01 * max(rt["base"], rt["new"]):
                parts.append((lab, rr))
        d = rt["new"] - rt["base"]
        if wall_b and abs(d) < TH["phase_wall"] / 100.0 * wall_b["value"]:
            continue
        txt = "Phase '%s' takes %s per rank in %s and %s in %s (%s)" % (
            name, LA.fmt(rt["base"], "s"), label_b, LA.fmt(rt["new"], "s"), label_n, fmt_change(rt["chg"], rt["chg_unit"]))
        if parts:
            txt += "; " + ", ".join("%s %s -> %s" % (lab, LA.fmt(x["base"], "s"), LA.fmt(x["new"], "s")) for lab, x in parts)
        addf("cmp_phase_faster" if d < 0 else "cmp_phase_slower", abs(d),
             "Phase '%s' got %s" % (name, "faster" if d < 0 else "slower"), txt + ".",
             [rt["ids"][0], rt["ids"][1], rt["ids"][2]] + [i for _, x in parts for i in x["ids"][:2]], phase=name)
    # phases present in one run only
    pb, pn = phase_set(Pb), phase_set(Pn)
    for name in sorted(set(pb) - set(pn)):
        i = C.add("base.phase[%s].time_incl_mean" % name, pb[name]["value"], "s", pb[name]["label"] + " (" + label_b + ")")
        addf("cmp_phase_removed", pb[name]["value"], "Phase '%s' only in %s" % (name, label_b),
             "Phase '%s' (%s per rank) does not occur in %s." % (name, LA.fmt(pb[name]["value"], "s"), label_n), [i], phase=name)
    for name in sorted(set(pn) - set(pb)):
        i = C.add("new.phase[%s].time_incl_mean" % name, pn[name]["value"], "s", pn[name]["label"] + " (" + label_n + ")")
        addf("cmp_phase_added", pn[name]["value"], "Phase '%s' only in %s" % (name, label_n),
             "Phase '%s' (%s per rank) does not occur in %s." % (name, LA.fmt(pn[name]["value"], "s"), label_b), [i], phase=name)
    fb = {finding_key(f): f for f in Pb["F"] if not f.get("info")}
    fn = {finding_key(f): f for f in Pn["F"] if not f.get("info")}
    status = {"resolved": [], "new": [], "persisting": []}

    def imp_ids(f, which, label):
        if f.get("impact_note") or f.get("info"):
            return []
        return [C.add("%s.finding[%s].impact" % (which, f["id"]), f["impact_s"], "s", "impact of %s finding %s: %s" % (label, f["id"], f["title"]))]

    for k, f in fb.items():
        if k not in fn:
            ev = imp_ids(f, "base", label_b)
            addf("cmp_resolved", f["impact_s"], "Resolved: " + f["title"],
                 "%s finding %s (%s) is not found in %s." % (label_b, f["id"], impact_text(f), label_n), ev,
                 phase=f.get("phase"), was=f["id"])
            status["resolved"].append(F[-1])
    for k, f in fn.items():
        if k not in fb:
            ev = imp_ids(f, "new", label_n)
            addf("cmp_new", f["impact_s"], "New: " + f["title"],
                 "%s finding %s (%s) was not found in %s. %s" % (label_n, f["id"], impact_text(f), label_b, f["text"]), ev,
                 phase=f.get("phase"), now=f["id"], suggestion=f.get("suggestion", ""))
            status["new"].append(F[-1])
        else:
            g = fb[k]
            ev = imp_ids(g, "base", label_b) + imp_ids(f, "new", label_n)
            addf("cmp_persisting", f["impact_s"], "Still present: " + f["title"],
                 "%s (%s) in %s, %s (%s) in %s." % (g["id"], impact_text(g), label_b, f["id"], impact_text(f), label_n), ev,
                 phase=f.get("phase"), was=g["id"], now=f["id"], suggestion=f.get("suggestion", ""))
            status["persisting"].append(F[-1])
    order = {"cmp_phase_slower": 0, "cmp_phase_faster": 0, "cmp_phase_added": 1, "cmp_phase_removed": 1, "cmp_new": 2,
             "cmp_persisting": 3, "cmp_resolved": 4}
    F.sort(key=lambda f: (order.get(f["category"], 9), -(f["impact_s"] or 0.0)))
    for j, f in enumerate(F):
        f["id"] = "F%d" % (j + 1)
    note = ""
    if not rows:
        note = ("The two profiles share no metrics (data collected: %s in %s, %s in %s), so only their findings can be set side "
                "by side; profile both runs the same way to compare them." % (meta_b["layers"] or "none", label_b,
                                                                              meta_n["layers"] or "none", label_n))
    elif sum(1 for x in rows if x["name"]) == 0:
        note = "The two profiles share only run-level metrics (no common phases, operations or kernels)."
    return C, F, {"rows": rows, "config": cfg, "head": head, "status": status, "phases": phases, "note": note}


def profile_meta(P, d):
    A = P["A"]
    run = A.get("run", {})
    layers = ["MPI"] if P["has_mpi"] else []
    if A.get("gpu"):
        layers.append("GPU (CUPTI)")
    if A.get("cpumem"):
        layers.append("CPU/memory")
    if P.get("K"):
        layers.append("Nsight Compute")
    return {"program": run.get("cmdline") or run.get("exe") or "", "mpi": (run.get("mpi_library") or "").strip(),
            "layers": ", ".join(layers), "dir": d}


# ------------------------------------------------------------------------------------------------
def facts_sheet(C, F, R, label_b, label_n, meta_b, meta_n):
    out = ["COMPARISON of two runs of the same application: %s (baseline) and %s (new)" % (label_b, label_n),
           "  %s program: %s" % (label_b, meta_b["program"]), "  %s program: %s" % (label_n, meta_n["program"])]
    if R["note"]:
        out.append("NOTE: " + R["note"])
    if R["config"]:
        out.append("CONFIGURATION DIFFERENCES (they make the runs unequal; say so when they explain a change)")
        for lab, vb, vn in R["config"]:
            out.append("  %s: %s in %s, %s in %s" % (lab, vb, label_b, vn, label_n))
    else:
        out.append("CONFIGURATION: same ranks, nodes, program line and MPI library")
    out.append("MEASURED CHANGES (%s -> %s; change relative, or in percentage points (pp) for shares)" % (label_b, label_n))
    for r in R["rows"]:
        ib, inn, ic = r["ids"]
        out.append("  %s%s: %s [%s] -> %s [%s]%s" % (
            scope(r), r["label"], LA.fmt(r["base"], r["unit"]), ib, LA.fmt(r["new"], r["unit"]), inn,
            " (%s [%s])" % (fmt_change(r["chg"], r["chg_unit"]), ic) if ic else " (%s)" % fmt_change(r["chg"], r["chg_unit"])))
    out.append("COMPARISON FINDINGS (phase changes first, then findings of the two runs matched by kind and phase)")
    for f in F:
        out.append("  [%s] %s. %s Evidence: %s.%s" % (f["id"], f["title"], f["text"], ", ".join(f["evidence"]) or "-",
                                                    " Suggested next step: " + f["suggestion"] if f.get("suggestion") else ""))
    return "\n".join(out)


SYSTEM = ("You are an expert HPC performance engineer. You compare two profiles of the same parallel application for "
          "the scientists who run it: what changed, why, and what to do next. You are precise and never invent measurements.")

BRIEF_INSTRUCTIONS = """Write a short comparison brief (at most 220 words) of these two runs, based only on the facts below.

Rules:
- Every number you mention must come from the facts and be followed by its id in brackets, e.g. "12.3 s [M4]".
- Refer to comparison findings by id, e.g. [F2]. Do not invent numbers, phases or causes.
- If the configurations differ (ranks, nodes, program arguments), say that first and how it limits the comparison.

Format (Markdown):
## Verdict
One or two sentences: faster or slower, by how much, and the main reason.
## What changed
Two to four bullets: the phases or operations whose time changed most, split into computation, MPI and waiting.
## Issues
Which issues were resolved, which are new, which remain (cite F ids).
## Next step
One concrete action.

FACTS
"""

INSTRUCTIONS = """Write a comparison report of these two runs, based only on the facts below.

Rules:
- Every number you mention must come from the facts and be followed by its id in brackets, e.g. "12.3 s [M4]".
- Refer to comparison findings by id, e.g. [F2]. Do not invent numbers, phases or causes.
- Separate effects of configuration differences (ranks, nodes, program arguments) from effects of code or system changes.

Format (Markdown):
## Summary
Two or three sentences: overall change and its main causes.
## Where the time changed
A numbered list of the phases and operations with the largest changes: what changed (computation, MPI, waiting) and the likely reason.
## Issues resolved, new and remaining
Cite the F ids, with the change of their impact.
## Recommendations
Two or three concrete next steps.
## Caveats
One or two bullets on what this comparison cannot tell (e.g. different configurations, run-to-run noise from a single run each).

FACTS
"""


def brief(F, R, label_b, label_n, top=3):
    """Rule-based brief for the HTML page: verdict and the main changes (the full lists are in their own sections)."""
    out = []
    h = R["head"]
    if h:
        r = h["row"]
        out.append("**Verdict:** %s is %s than %s: wall time %s -> %s (%s)." % (
            label_n, "faster" if h["faster"] else "slower (or equal)", label_b, LA.fmt(r["base"], "s"), LA.fmt(r["new"], "s"),
            fmt_change(r["chg"], r["chg_unit"])))
    if R["config"]:
        out.append("")
        out.append("The runs differ in configuration (%s), which can explain part of the change." % ", ".join(c[0] for c in R["config"]))
    main = [f for f in F if f["category"] in ("cmp_phase_slower", "cmp_phase_faster", "cmp_new")][:top]
    if main:
        out += ["", "**Main changes:**", ""] + ["%d. %s (%s)" % (i, f["text"], f["id"]) for i, f in enumerate(main, 1)]
    st = R["status"]
    out += ["", "**Findings:** %d resolved, %d new, %d still present." % (len(st["resolved"]), len(st["new"]), len(st["persisting"]))]
    return "\n".join(out)


def deterministic(C, F, R, label_b, label_n, meta_b, meta_n):
    out = ["# vibeprof comparison: %s vs %s" % (label_n, label_b), "",
           "**Baseline (%s):** `%s`  " % (label_b, meta_b["program"]), "**New (%s):** `%s`" % (label_n, meta_n["program"]), ""]
    h = R["head"]
    if h:
        r = h["row"]
        out += ["**Verdict:** %s is %s: wall time %s -> %s (%s)." % (label_n, "faster" if h["faster"] else "slower or equal",
                                                                     LA.fmt(r["base"], "s"), LA.fmt(r["new"], "s"),
                                                                     fmt_change(r["chg"], r["chg_unit"])), ""]
    if R["note"]:
        out += ["**Note:** " + R["note"], ""]
    if R["config"]:
        out += ["**Configuration differences:**", ""] + ["- %s: %s -> %s" % c for c in R["config"]] + [""]
    out += ["## Comparison findings", ""]
    for f in F:
        out.append("- **%s** (%s): %s" % (f["title"], f["id"], f["text"]))
        if f.get("suggestion") and f["category"] in ("cmp_new", "cmp_persisting"):
            out.append("  *Suggestion:* " + f["suggestion"])
    out += ["", "## Measured changes", "", "| quantity | %s | %s | change |" % (label_b, label_n), "|---|---:|---:|---:|"]
    for r in R["rows"]:
        out.append("| %s%s | %s | %s | %s |" % ("%s `%s`: " % (KIND.get(r["kind"], r["kind"]), r["name"]) if r["name"] else "", r["label"],
                                             LA.fmt(r["base"], r["unit"]), LA.fmt(r["new"], r["unit"]), fmt_change(r["chg"], r["chg_unit"])))
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------
def render_html(path, C, F, R, label_b, label_n, meta_b, meta_n, det_md, llm):
    ids = [m["id"] for m in C.items] + [f["id"] for f in F]
    e = html.escape
    tiles = []
    h = R["head"]
    if h:
        r = h["row"]
        tiles.append(("Wall time", "%s → %s" % (LA.fmt(r["base"], "s"), LA.fmt(r["new"], "s")), fmt_change(r["chg"], r["chg_unit"])))
    for k, lab in (("run.mpi_frac", "Time in MPI"), ("gpu.util_mean", "GPU busy"), ("ncu.kernel_time", "Profiled kernel time")):
        r = next((x for x in R["rows"] if x["key"] == k), None)
        if r:
            tiles.append((lab, "%s → %s" % (LA.fmt(r["base"], r["unit"]), LA.fmt(r["new"], r["unit"])), fmt_change(r["chg"], r["chg_unit"])))
    st = R["status"]
    tiles.append(("Findings", "%d resolved · %d new" % (len(st["resolved"]), len(st["new"])), "%d still present" % len(st["persisting"])))
    tiles_html = "".join('<div class="tile"><div class="label">%s</div><div class="value">%s</div><div class="note">%s</div></div>'
                         % (e(a), e(b), e(c)) for a, b, c in tiles)
    # paired bars: phase time per rank, baseline vs new
    ph = [x for x in R["rows"] if x["kind"] == "phase" and x["field"] == "time_incl_mean"]
    chart = ""
    if ph:
        W, lw, rowh, bh = 760, 200, 34, 11
        vmax = max(max(x["base"], x["new"]) for x in ph) or 1.0
        H = len(ph) * rowh + 8
        parts = ['<svg viewBox="0 0 %d %d" width="100%%" role="img" aria-label="phase time per rank, %s vs %s">' % (W, H, e(label_b), e(label_n))]
        for i, x in enumerate(ph):
            y = i * rowh + 4
            parts.append('<text x="%d" y="%d" text-anchor="end" class="lbl">%s</text>' % (lw - 8, y + bh + 4, e(x["name"][:34])))
            for j, (v, var, lab) in enumerate(((x["base"], "--deemph", label_b), (x["new"], "--series-1", label_n))):
                w = max(1.0, (W - lw - 90) * v / vmax)
                parts.append('<rect x="%d" y="%d" width="%.1f" height="%d" rx="2" style="fill:var(%s)"><title>%s · %s: %s</title></rect>'
                             % (lw, y + j * (bh + 2), w, bh, var, e(x["name"]), e(lab), e(LA.fmt(v, "s"))))
                parts.append('<text x="%.1f" y="%d" class="val">%s</text>' % (lw + w + 5, y + j * (bh + 2) + bh - 1, e(LA.fmt(v, "s"))))
        parts.append("</svg>")
        chart = ('<section class="card"><h2>Phase time per rank</h2><p class="desc">Inclusive time per rank (mean) of the phases '
                 'compared in detail.</p><div class="legend"><span><i style="background:var(--deemph)"></i>%s</span>'
                 '<span><i style="background:var(--series-1)"></i>%s</span></div>%s</section>' % (e(label_b), e(label_n), "".join(parts)))
    rows = "".join("<tr><td>%s</td><td class=num>%s</td><td class=num>%s</td><td class=num>%s</td><td>%s</td></tr>" % (
        e(scope(r) + r["label"]), e(LA.fmt(r["base"], r["unit"])),
        e(LA.fmt(r["new"], r["unit"])), e(fmt_change(r["chg"], r["chg_unit"])), " ".join(i for i in r["ids"] if i)) for r in R["rows"])
    finds = "".join('<div class="finding"><div class="ftitle"><span class="fid">%s</span> %s</div><div class="meta">%s</div><p>%s</p>%s</div>' % (
        e(f["id"]), e(f["title"]), e(f["category"].replace("cmp_", "").replace("_", " ")), e(f["text"]),
        '<p class="sugg"><em>Suggestion:</em> %s</p>' % e(f["suggestion"]) if f.get("suggestion") and f["category"] in ("cmp_new", "cmp_persisting") else "")
        for f in F)
    if llm:
        c = llm["check"]
        chk = '<div class="%s">%s%d citations; %d unknown id(s); %d number(s) not found in the data</div>' % (
            "ok" if c["ok"] else "warn", "" if c["citations"] else "No citations: this text is not grounded in the data. ",
            c["citations"], len(c["unknown_ids"]), len(c["unsupported"]))
        interp = ('<section class="card"><h2>Comparison brief</h2><p class="desc">Written by %s from the comparison facts; checked '
                  'automatically.</p><div class="prose">%s</div><div class="check">%s</div></section>' % (e(llm["model"]), LP.md_to_html(llm["text"], ids), chk))
    else:
        interp = ('<section class="card"><h2>Comparison brief</h2><p class="desc">Rule-based (no LLM).</p><div class="prose">%s</div></section>'
                  % LP.md_to_html(brief(F, R, label_b, label_n), ids))
    cfg = ""
    if R["config"]:
        cfg = ('<section class="card"><h2>Configuration differences</h2><div class="tablewrap"><table><tr><th>setting</th><th>%s</th>'
               '<th>%s</th></tr>%s</table></div></section>' % (e(label_b), e(label_n), "".join(
                   "<tr><td>%s</td><td>%s</td><td>%s</td></tr>" % (e(a), e(b), e(c)) for a, b, c in R["config"])))
    extra_css = (".legend span{margin-right:16px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}"
                 "svg .lbl{fill:var(--text-secondary);font-size:12px}svg .val{fill:var(--text-muted);font-size:11px}"
                 ".finding{border-top:1px solid var(--border);padding:8px 0}.fid{color:var(--text-muted);font-variant-numeric:tabular-nums}"
                 "td.num{text-align:right;font-variant-numeric:tabular-nums}")
    page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>vibeprof comparison</title><style>%s%s</style></head>
<body><div class="viz-root"><div class="wrap">
<header><h1>Comparison: %s vs %s</h1><div class="sub">%s: %s</div><div class="sub">%s: %s</div></header>
<div class="toolbar"><button id="theme" type="button">Toggle light/dark</button></div>
<div class="tiles">%s</div>
%s
%s
%s
<section class="card"><h2>Comparison findings</h2><p class="desc">Phase changes first, then the findings of both runs matched by kind and phase.</p>%s</section>
%s
<section class="card"><h2>Measured changes</h2><p class="desc">Metrics present in both runs that changed (relative change; percentage points for shares).</p>
<div class="tablewrap"><table><tr><th>quantity</th><th>%s</th><th>%s</th><th>change</th><th>ids</th></tr>%s</table></div></section>
</div></div>
<script>document.getElementById('theme').addEventListener('click', () => {
  const dark = getComputedStyle(document.querySelector('.viz-root')).colorScheme === 'dark';
  document.documentElement.setAttribute('data-theme', dark ? 'light' : 'dark'); });</script>
</body></html>
""" % (LP.CSS, extra_css, e(label_n), e(label_b), e(label_b), e(meta_b["program"]), e(label_n), e(meta_n["program"]), tiles_html,
       '<section class="card"><div class="warn">%s</div></section>' % e(R["note"]) if R["note"] else "", interp, cfg, finds, chart, e(label_b), e(label_n), rows)
    with open(path, "w") as f:
        f.write(page)


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", help="profile directory of the baseline run")
    ap.add_argument("new", help="profile directory of the new run")
    ap.add_argument("-o", "--out", help="output directory (default: NEW/analysis/compare-<baseline name>)")
    ap.add_argument("--label-base", help="name of the baseline in the text (default: its directory name)")
    ap.add_argument("--label-new", help="name of the new run in the text (default: its directory name)")
    ap.add_argument("--brief", action="store_true", help="short LLM brief instead of a full comparison report")
    ap.add_argument("--png", action="store_true", help=argparse.SUPPRESS)          # accepted for vibeprof-srun, unused
    ap.add_argument("--map-reduce", action="store_true", help=argparse.SUPPRESS)   # accepted for vibeprof-srun, unused
    RP.add_llm_args(ap)
    a = ap.parse_args()
    questions = RP.read_all_questions(a, ap)
    nb = os.path.basename(os.path.normpath(a.baseline))
    nn = os.path.basename(os.path.normpath(a.new))
    label_b = a.label_base or nb
    label_n = a.label_new or (nn if nn != nb else nn + " (new)")
    out = a.out or os.path.join(a.new, "analysis", "compare-" + nb)
    os.makedirs(out, exist_ok=True)

    Pb = RP.analyze_profile(a.baseline, a.ncu_bin)
    Pn = RP.analyze_profile(a.new, a.ncu_bin)
    meta_b, meta_n = profile_meta(Pb, a.baseline), profile_meta(Pn, a.new)
    C, F, R = compare(Pb, Pn, label_b, label_n, meta_b, meta_n)
    sheet = facts_sheet(C, F, R, label_b, label_n, meta_b, meta_n)
    det = deterministic(C, F, R, label_b, label_n, meta_b, meta_n)
    w = lambda name, s: open(os.path.join(out, name), "w").write(s)
    w("compare-facts.txt", sheet + "\n")
    w("compare.json", json.dumps({"baseline": a.baseline, "new": a.new, "config": R["config"], "metrics": C.items, "findings": F}, indent=1))
    st = R["status"]
    print("vibeprof: compared %s with %s: %d changed metrics, %d phase changes, %d resolved / %d new / %d remaining findings -> %s" % (
        label_n, label_b, len(R["rows"]), sum(1 for f in F if f["category"].startswith("cmp_phase")),
        len(st["resolved"]), len(st["new"]), len(st["persisting"]), out))

    llm = None
    if a.model:
        try:
            a.model = vibeprof_model.resolve(a.model)
        except (ValueError, RuntimeError) as e:
            print("vibeprof: model: %s - falling back to the rule-based comparison" % e, file=sys.stderr)
            a.model = None
    if a.model:
        instr = BRIEF_INSTRUCTIONS if a.brief else INSTRUCTIONS
        if questions and a.brief:
            instr = instr.replace("(at most 220 words)", "(at most %d words)" % (220 + 80 * len(questions)))
        prompt = {"id": "compare", "max_tokens": (450 if a.brief else a.max_tokens) + 150 * len(questions),
                  "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": LA.with_questions(instr, questions) + sheet}]}
        try:
            text = RP.run_llm([prompt], a, out, "compare")["compare"]
            n_ranks = max(int(Pb["A"].get("n_ranks", 1)), int(Pn["A"].get("n_ranks", 1)))
            check = RP.validate(text, {"n_ranks": n_ranks}, C, F, sheet + "\n" + "\n".join(questions))
            asked = ("**Questions asked:**\n\n" + "\n".join("%d. %s" % (i, q) for i, q in enumerate(questions, 1)) + "\n\n" if questions else "")
            llm = {"text": asked + text, "check": check, "model": os.path.basename(a.model)}
            print("vibeprof: LLM text: %d citations, %d unknown ids, %d unsupported numbers"
                  % (check["citations"], len(check["unknown_ids"]), len(check["unsupported"])))
        except RuntimeError as e:
            print("vibeprof: %s - falling back to the rule-based comparison" % e, file=sys.stderr)
    md = []
    if llm:
        c = llm["check"]
        md += ["# Comparison brief", "", "*Written by %s from the comparison facts.*" % llm["model"], "", llm["text"], "", "---", "",
               "**Validation:** %s%d citations; unknown ids: %s; numbers not found in the data: %s." % (
                   "" if c["citations"] else "NO CITATIONS - the text is not grounded in the data; ", c["citations"],
                   ", ".join(c["unknown_ids"]) or "none", ", ".join(c["unsupported"]) or "none"), "", ""]
    md.append(det)
    w("compare.md", "\n".join(md))
    render_html(os.path.join(out, "compare.html"), C, F, R, label_b, label_n, meta_b, meta_n, det, llm)
    print("vibeprof: wrote", os.path.join(out, "compare.md"))
    print("vibeprof: wrote", os.path.join(out, "compare.html"))


if __name__ == "__main__":
    main()
