#!/usr/bin/env python3
"""vibeprof_report.py - one command from a profile directory to a finished report.

Steps:
  1. analyze the profile (metrics with ids, rule-based findings)
  2. write summary.md (full, deterministic) and brief.md (verdict + top issues + suggestions)
  3. write the interactive report.html (and PNG figures with --png)
  4. optionally (--model) let an LLM interpret the facts, running the prompts through
     vibeprof_llm on the cluster itself (no server, no network)
  5. validate the LLM text: every [M#]/[F#] must exist and every number must appear in the data
  6. write report.md and report.html with the interpretation and the validation result

Examples:
  vibeprof_report.py $PROFILE                         # rule-based brief, plots
  vibeprof_report.py $PROFILE --brief --model m.gguf  # short LLM interpretation + suggestions
  vibeprof_report.py $PROFILE --model m.gguf --map-reduce --launcher "srun -n 4"
  vibeprof_report.py $PROFILE --brief --model hf:bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf

GPU kernel metrics: when PROFILE/ncu/ holds Nsight Compute reports (vibeprof-srun --ncu), they are exported
with `ncu --import` (--ncu-bin) and analyzed per kernel and per GPU; with MPI rank profiles in PROFILE as well,
one report covers both, otherwise the report covers the GPU kernels only.
"""
import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vibeprof_analyze as LA  # noqa: E402
import vibeprof_plot as LP  # noqa: E402
import vibeprof_model  # noqa: E402
import vibeprof_ncu as NC  # noqa: E402
import vibeprof_cpumem as CM  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LLM_BIN = os.path.normpath(os.path.join(HERE, "..", "..", "build", "vibeprof_llm"))


# ------------------------------------------------------------------------------------------------
# LLM execution through vibeprof_llm
def llm_env(llm_bin):
    """Environment for the LLM step: the engine's build-time library path (vibeprof_llm.env, written by CMake
    next to the binary) in front of the job's LD_LIBRARY_PATH, so an engine built under PrgEnv-gnu finds its
    MPI in a job that loads the application's PrgEnv. The launcher passes the environment to the ranks."""
    path = os.path.join(os.path.dirname(os.path.abspath(llm_bin)), "vibeprof_llm.env")
    env = dict(os.environ)
    try:
        with open(path) as f:
            for line in f:
                k, sep, v = line.strip().partition("=")
                if k == "LD_LIBRARY_PATH" and sep and v:
                    cur = env.get("LD_LIBRARY_PATH", "")
                    env[k] = v + (":" + cur if cur else "")
                    print("vibeprof: LLM step uses the engine's build-time library path from %s" % path, flush=True)
    except OSError:
        pass
    return env


def run_llm(prompts, a, work, tag):
    """prompts: list of {"id", "messages", "max_tokens"}; returns {id: text}."""
    pin = os.path.join(work, "llm-%s-in.jsonl" % tag)
    pout = os.path.join(work, "llm-%s-out.jsonl" % tag)
    with open(pin, "w") as f:
        for p in prompts:
            f.write(json.dumps({"messages": p["messages"], "max_tokens": p["max_tokens"]}) + "\n")
    cmd = shlex.split(a.launcher) + [a.llm_bin, "-m", a.model, "-p", pin, "-n", str(len(prompts)),
                                     "--chat", a.chat, "--temp", "0", "--osl-from-data", "--ignore-eos", "off",
                                     "-c", str(a.ctx), "--output", pout] + (["--model-stage", a.model_stage] if a.model_stage else []) + shlex.split(a.llm_args)
    # the context must hold the longest prompt plus its answer (about 3.2 characters per token, with margin)
    need = max(sum(len(m["content"]) for m in p["messages"]) / 3.2 + p["max_tokens"] for p in prompts) + 512
    ctx = a.ctx
    while ctx < need and ctx < 32768:
        ctx *= 2
    if ctx != a.ctx:
        print("vibeprof: prompt needs about %d tokens; using a context of %d (--ctx)" % (need, ctx), flush=True)
        cmd[cmd.index("-c") + 1] = str(ctx)
    env = llm_env(a.llm_bin)
    print("vibeprof: running", " ".join(shlex.quote(c) for c in cmd), flush=True)
    log = os.path.join(work, "llm-%s.log" % tag)
    with open(log, "w") as lf:
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    if rc != 0 or not os.path.exists(pout):
        try:
            with open(log, errors="replace") as lf:
                tail = [l.rstrip() for l in lf.readlines()[-8:] if l.strip()]
        except OSError:
            tail = []
        hint = ""
        if rc == 127:
            hint = ("\n  exit 127: the launcher could not start %s or the loader could not find one of its shared "
                    "libraries;\n  check with: ldd %s | grep 'not found'" % (a.llm_bin, a.llm_bin))
        raise RuntimeError("LLM run failed (exit %d); see %s%s%s" % (
            rc, log, "".join("\n  | " + l for l in tail), hint))
    out = {}
    with open(pout) as f:
        for line in f:
            r = json.loads(line)
            out[prompts[r["record"]]["id"]] = r["text"].strip()
    missing = [p["id"] for p in prompts if p["id"] not in out]
    if missing:
        raise RuntimeError("LLM produced no text for %s; see %s" % (", ".join(missing), log))
    return out


# ------------------------------------------------------------------------------------------------
# validation
NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")


def allowed_numbers(A, M, F, sheet):
    vals = set()
    for m in M.items:
        v = m["value"]
        if isinstance(v, (int, float)) and v == v:
            vals.update({float(v), float(v) * 1e3, float(v) * 1e6})
    for f in F:
        for k in ("impact_s", "impact_pct"):
            if isinstance(f.get(k), (int, float)):
                vals.update({float(f[k]), float(f[k]) * 1e3})
    for t in NUM.findall(sheet):
        try:
            vals.add(float(t.replace(",", "")))
        except ValueError:
            pass
    vals.update(float(i) for i in range(0, max(11, A["n_ranks"] + 1)))
    return sorted(vals)


def number_ok(tok, vals):
    s = tok.replace(",", "")
    try:
        x = float(s)
    except ValueError:
        return True
    # tolerance: half a unit of the last digit written, plus 0.6% for rounding of derived values
    dec = len(s.split(".")[1]) if "." in s and "e" not in s.lower() else 0
    tol = 0.5 * 10 ** (-dec) + 0.006 * abs(x)
    return any(abs(abs(x) - abs(v)) <= tol for v in vals)


def validate(text, A, M, F, sheet):
    known = {m["id"] for m in M.items} | {f["id"] for f in F}
    cites = re.findall(r"\[((?:[MF]\d+)(?:\s*,\s*[MF]\d+)*)\]", text)
    ids = [i.strip() for c in cites for i in c.split(",")]
    unknown = sorted({i for i in ids if i not in known}, key=lambda x: (x[0], int(x[1:])))
    # numbers outside citations, list markers, headings and code
    body = re.sub(r"`[^`]*`", " ", text)
    body = re.sub(r"\[[MF]\d+(?:\s*,\s*[MF]\d+)*\]", " ", body)
    body = re.sub(r"(?m)^\s*(?:\d+[.)]|#+)\s", " ", body)
    body = re.sub(r"\b[\w./-]+\.(?:c|cc|cpp|cxx|f|f90|F90|h|hpp):\d+", " ", body)  # source locations
    body = re.sub(r"\b(?:MPI|MPI_\w+|[A-Za-z]+\d+[A-Za-z\d]*)\b", " ", body)      # names like node12, MPI-3
    vals = allowed_numbers(A, M, F, sheet)
    unsupported = []
    for tok in NUM.findall(body):
        if not number_ok(tok, vals) and tok not in unsupported:
            unsupported.append(tok)
    return {"citations": len(ids), "unknown_ids": unknown, "unsupported": unsupported,
            "ok": bool(ids) and not unknown and not unsupported}


# ------------------------------------------------------------------------------------------------
def read_questions(path):
    """Questions from a file: plain text (one per line, '#' comments), or JSON lines / a JSON list whose items are
    strings or objects with "question", "prompt" or "text", or chat "messages" (the last user message is used)."""
    with open(path) as f:
        raw = f.read()
    def item(x):
        if isinstance(x, str):
            return x
        if isinstance(x, dict):
            for k in ("question", "prompt", "text"):
                if isinstance(x.get(k), str):
                    return x[k]
            users = [m.get("content") for m in x.get("messages", []) if isinstance(m, dict) and m.get("role") == "user"]
            if users and isinstance(users[-1], str):
                return users[-1]
        raise ValueError("%s: cannot read a question from %r" % (path, str(x)[:80]))
    body = raw.strip()
    if body.startswith("["):
        return [item(x) for x in json.loads(body)]
    if body.startswith("{"):
        return [item(json.loads(line)) for line in body.splitlines() if line.strip()]
    return [l.strip() for l in body.splitlines() if l.strip() and not l.lstrip().startswith("#")]


def analyze_profile(profile_dir, ncu_bin="ncu"):
    """Analysis of one profile (MPI rank profiles and/or Nsight Compute reports), as the report shows it.
    -> dict: A, M, F, sheet, brief, summary, has_mpi, K (Nsight Compute analysis or None)."""
    has_mpi = bool(glob.glob(os.path.join(profile_dir, "rank-*.json")))
    has_ncu = NC.has_ncu(profile_dir)
    if not has_mpi and not has_ncu:
        sys.exit("vibeprof: no rank profiles (rank-*.json) or Nsight Compute reports (ncu/*.ncu-rep) in %s" % profile_dir)
    launches, K, warn = [], None, []
    if has_ncu:
        warn = NC.export(profile_dir, ncu_bin)
        for x in warn:
            print("vibeprof: " + x, file=sys.stderr)
        launches, rules, nmeta = NC.load(profile_dir)
        if not launches and not has_mpi:
            sys.exit("vibeprof: no profiled kernel launches in %s" % NC.ncu_dir(profile_dir))
    if has_mpi:
        run, ranks = LA.load(profile_dir)
        A, M = LA.analyze(run, ranks)
        F = LA.findings(A, M)
        if CM.present(ranks):
            A["cpumem"] = CM.analyze(A, M, ranks)
            CM.findings(A["cpumem"], A, M, F)
        if launches:
            K = A["ncu"] = NC.analyze(launches, rules, M, nmeta)
            K["warnings"] += warn
            K["ranks_spec"] = NC.run_meta(profile_dir).get("ranks", "")
            NC.findings(K, M, F)
        sheet = LA.facts_sheet(A, M, F)
        brief = LA.brief_report(A, M, F)
        summary = LA.deterministic_report(A, M, F)
    else:
        meta = NC.run_meta(profile_dir)
        M = LA.Metrics()
        K = NC.analyze(launches, rules, M, nmeta)
        K["warnings"] += warn
        K["ranks_spec"] = meta.get("ranks", "")
        F = []
        NC.findings(K, M, F)
        A = NC.gpu_only_A(K, M, meta)
        sheet = NC.facts_sheet(K, M, F, meta)
        brief = NC.brief_report(K, M, F, meta)
        summary = NC.deterministic_report(K, M, F, meta)
    return {"A": A, "M": M, "F": F, "sheet": sheet, "brief": brief, "summary": summary, "has_mpi": has_mpi, "K": K}


def add_llm_args(ap):
    """Options of the LLM step (and of Nsight Compute export), shared with vibeprof_compare.py."""
    ap.add_argument("--model", help="GGUF model for the LLM interpretation: a path, or hf:<owner>/<repo>/<file.gguf> "
                                    "(downloaded once into $VIBEPROF_MODEL_DIR, default ~/.cache/vibeprof/models); "
                                    "omit for the rule-based report only")
    ap.add_argument("--ask", action="append", default=[], metavar="TEXT",
                    help="question or focus for the LLM, answered first (repeatable), e.g. "
                         "--ask \"How severe is the load imbalance and how can it be mitigated?\"")
    ap.add_argument("--ask-file", metavar="FILE", help="questions from a file: one per line, or JSON lines with "
                                                      "\"question\"/\"prompt\" (or chat \"messages\")")
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--llm-bin", default=DEFAULT_LLM_BIN, help="path to vibeprof_llm (default: %(default)s)")
    ap.add_argument("--launcher", default=os.environ.get("VIBEPROF_LLM_LAUNCHER", "mpirun -np 2"),
                    help='MPI launcher for the LLM step, e.g. "srun -n 4 --overlap" (env VIBEPROF_LLM_LAUNCHER)')
    ap.add_argument("--ctx", type=int, default=8192, help="LLM context size")
    ap.add_argument("--chat", default="on", choices=["on", "off", "auto"], help="apply the model's chat template")
    ap.add_argument("--model-stage", metavar="DIR", default=os.environ.get("VIBEPROF_MODEL_STAGE", ""),
                    help="copy the model to node-local DIR (e.g. /local/scratch) once per node before loading "
                         "(env VIBEPROF_MODEL_STAGE)")
    ap.add_argument("--llm-args", default="", help="extra vibeprof_llm arguments, e.g. \"-ngl 99\"")
    ap.add_argument("--ncu-bin", default=os.environ.get("VIBEPROF_NCU", "ncu"),
                    help="ncu executable for exporting Nsight Compute reports in PROFILE/ncu (env VIBEPROF_NCU)")


def read_all_questions(a, ap):
    questions = list(a.ask)
    if a.ask_file:
        try:
            questions += read_questions(a.ask_file)
        except (OSError, ValueError) as e:
            ap.error("--ask-file: %s" % e)
    questions = [q.strip() for q in questions if q.strip()]
    if questions and not a.model:
        print("vibeprof: --ask needs --model (an LLM answers the questions); writing the rule-based report only",
              file=sys.stderr)
    return questions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile_dir")
    ap.add_argument("-o", "--out", help="output directory (default: PROFILE/analysis)")
    ap.add_argument("--png", action="store_true", help="also write static PNG figures")
    ap.add_argument("--brief", action="store_true", help="short interpretation: verdict + top issues + suggestions")
    ap.add_argument("--map-reduce", action="store_true", help="LLM: one note per top-level phase, then a combined report")
    add_llm_args(ap)
    a = ap.parse_args()
    questions = read_all_questions(a, ap)

    out = a.out or os.path.join(a.profile_dir, "analysis")
    P = analyze_profile(a.profile_dir, a.ncu_bin)
    os.makedirs(out, exist_ok=True)
    A, M, F, sheet, brief, summary, has_mpi, K = (P[k] for k in ("A", "M", "F", "sheet", "brief", "summary", "has_mpi", "K"))
    w = lambda name, s: open(os.path.join(out, name), "w").write(s)
    w("metrics.json", json.dumps(LA.to_json(A, M, F) if has_mpi else {"metrics": M.items, "findings": F}, indent=1))
    w("findings.json", json.dumps(F, indent=1))
    w("summary.md", summary)
    w("brief.md", brief)
    w("facts.txt", sheet + "\n")
    if has_mpi:
        print("vibeprof: %d ranks, %d phases, %d findings%s -> %s" % (A["n_ranks"], len(A["phases"]), len(F),
              " (with %d GPU kernels from Nsight Compute)" % len(K["kernels"]) if K else "", out))
    else:
        print("vibeprof: Nsight Compute: %d launches of %d kernels on %d GPU(s), %d findings -> %s" % (
            K["launches"], len(K["kernels"]), len(K["gpus"]), len(F), out))

    llm = None
    if a.model:
        try:
            a.model = vibeprof_model.resolve(a.model)
        except (ValueError, RuntimeError) as e:
            print("vibeprof: model: %s - falling back to the rule-based brief" % e, file=sys.stderr)
            a.model = None
    if a.model:
        try:
            if not has_mpi:
                prompts = NC.build_prompts(sheet, brief=a.brief, questions=questions, max_tokens=a.max_tokens)
                text = run_llm(prompts, a, out, "brief" if a.brief else "report")[prompts[0]["id"]]
            elif a.map_reduce and not a.brief:
                _, phase_prompts = LA.build_prompts(A, M, F, map_reduce=True, max_tokens=a.max_tokens)
                notes = run_llm(phase_prompts, a, out, "phases") if phase_prompts else {}
                note_txt = "\n".join("[%s]\n%s\n" % (k.split(":", 1)[1], v) for k, v in notes.items()) or "(none)"
                final = {"id": "report", "max_tokens": a.max_tokens + 150 * len(questions),
                         "messages": [{"role": "system", "content": LA.SYSTEM},
                                      {"role": "user", "content": LA.with_questions(LA.FINAL_INSTRUCTIONS.replace("{notes}", note_txt),
                                                                                    questions) + sheet}]}
                text = run_llm([final], a, out, "final")["report"]
                w("phase_notes.md", note_txt)
            else:
                _, prompts = LA.build_prompts(A, M, F, max_tokens=a.max_tokens, brief=a.brief, questions=questions)
                text = run_llm(prompts, a, out, "brief" if a.brief else "report")[prompts[0]["id"]]
            # numbers quoted from the user's own questions are not invented by the model
            check = validate(text, A, M, F, sheet + "\n" + "\n".join(questions))
            asked = ("**Questions asked:**\n\n" + "\n".join("%d. %s" % (i, q) for i, q in enumerate(questions, 1)) + "\n\n"
                     if questions else "")
            llm = {"text": asked + text, "check": check, "model": os.path.basename(a.model)}
            print("vibeprof: LLM text: %d citations, %d unknown ids, %d unsupported numbers"
                  % (check["citations"], len(check["unknown_ids"]), len(check["unsupported"])))
        except RuntimeError as e:
            print("vibeprof: %s - falling back to the rule-based brief" % e, file=sys.stderr)

    md = []
    if llm:
        c = llm["check"]
        md += ["# Performance report", "", "*Interpretation written by %s from the measured facts.*" % llm["model"], "",
               llm["text"], "", "---", "",
               "**Validation:** %s%d citations; unknown ids: %s; numbers not found in the data: %s." % (
                   "" if c["citations"] else "NO CITATIONS - the text is not grounded in the data; ", c["citations"], ", ".join(c["unknown_ids"]) or "none", ", ".join(c["unsupported"]) or "none"),
               "Treat flagged statements with care; the rule-based findings below are computed directly from the profile.", ""]
    if questions and not llm:
        md += ["**Questions** (not answered: no LLM ran; pass --model):", ""] + \
              ["%d. %s" % (i, q) for i, q in enumerate(questions, 1)] + [""]
    md.append(brief if not llm else "")
    md.append(summary)
    w("report.md", "\n".join(md))
    LP.render_html(A, M, F, os.path.join(out, "report.html"), brief, llm)
    print("vibeprof: wrote", os.path.join(out, "report.md"))
    print("vibeprof: wrote", os.path.join(out, "report.html"))
    if a.png:
        for f in LP.render_png(A, M, F, out):
            print("vibeprof: wrote", f)


if __name__ == "__main__":
    main()
