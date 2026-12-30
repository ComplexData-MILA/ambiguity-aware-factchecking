#!/usr/bin/env python3
"""
Experiment E7 (FAccT 2027 revision): re-score the reasoning flags with the judge configuration
that Table 5 validated.

Why
---
The prompt-sensitivity study (Table 5) tests prompts whose baseline ("v1") is the production
criteria PLUS few-shot worked examples, with the evidence formatted as in the Table-5 samples (COVIDFact: first 5 items with source host;
FEVER: all items, bare snippets). The production judges
in src/output_layer/reasoning/ have no worked examples and see all retrieved items. On the same
100 outputs the two configurations disagree strongly for evidence-reasoning failure
(COVIDFact: 91% vs 30% flagged, kappa 0.05). This script re-scores every audited output with
the validated configuration so that the paper's numbers and its validation table agree.

Sub-commands
------------
  run       Re-judge outputs. Checkpointed (JSONL per dataset and metric), resumable, parallel.
            python scripts/experiment_e7_rejudge.py run --dataset all --workers 4
  diagnose  2x2 check on the 100-claim COVIDFact and FEVER samples for evidence-reasoning:
            {production prompt, few-shot prompt} x {evidence capped at 5, all evidence}.
            python scripts/experiment_e7_rejudge.py diagnose
  merge     Build results/<dataset>/merged_per_claim_v2.csv: old flags kept as <flag>_v1, new
            flags in place; print old-vs-new rates, agreement and kappa, Section 5.3 rates among
            correct verdicts, and the Table 3 deltas with the new flags.
            python scripts/experiment_e7_rejudge.py merge

Requires a local Ollama server with llama3.1:8b (OLLAMA_BASE_URL / OLLAMA_MODEL env vars as in
the rest of the repo). Downstream scripts (E1, E2, E3) read the new file when
SAFEFC_MERGED=merged_per_claim_v2.csv is set in the environment.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
PS_SCRIPTS = REPO / "data/prompt_sensitivity/scripts"
for p in (str(PS_SCRIPTS), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

# dataset -> list of (scores file, claim column)
SOURCES: dict[str, list[tuple[Path, str]]] = {
    "fever_4000": [(REPO / "data/experiments/fever_4000/fever_claims_slice_4000_scores_evidence.csv", "claim")],
    "covidfact": [(REPO / "data/experiments/covidfact/covidfact_veracity_results_full.csv", "claim_text")],
    "faviq": [(REPO / "data/experiments/faviq/faviq_claims_slice_1000_scores_evidence.csv", "claim")],
    "scinlp": [(REPO / f"data/experiments/scinlp/scinlp_{s}_scores_evidence.csv", "claim") for s in ("train", "dev", "test")],
}
# metric name in merged_per_claim.csv -> (metrics module, result field)
METRICS = {
    "evidence_reasoning_failure": ("metrics.reasoning_evidence_integration", "phi_er"),
    "temporal_reasoning_failure": ("metrics.reasoning_temporal", "phi_tr"),
    "internal_contradiction": ("metrics.reasoning_internal_contradiction", "phi_ic"),
    "ambiguity_awareness_failure": ("metrics.reasoning_ambiguity_awareness", "ambiguity_awareness_failure"),
}
VARIANT_V1 = 0  # the Table-5 baseline: production criteria + few-shot worked examples


# ---------- inputs ---------- #

def source_name_from_url(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


# Evidence formatting used by the Table-5 samples differs between datasets:
#   covid : data/sample_100.csv        -> first 5 items, id "e<i>", text = snippet + " (host)"
#   fever : data/sample_fever_100.csv  -> all items, id = url, text = bare snippet (same as production)
# FaVIQ and SciNLP were not in Table 5; they use the fever/production format.
EVIDENCE_FORMAT_DEFAULT = {"covidfact": "covid", "fever_4000": "fever", "faviq": "fever", "scinlp": "fever"}


def evidence_items(raw: str, fmt: str) -> list[dict[str, str]]:
    try:
        d = json.loads(raw) if isinstance(raw, str) and raw.strip() else {}
    except Exception:
        d = {}
    items = []
    for idx, (url, text) in enumerate(d.items()):
        snippet = str(text or "").strip() or str(url)
        if fmt == "covid":
            if idx >= 5:
                break
            host = source_name_from_url(str(url))
            items.append({"id": f"e{idx}", "text": f"{snippet} ({host})" if host else snippet})
        else:
            items.append({"id": str(url), "text": snippet})
    return items


def load_outputs(ds: str) -> pd.DataFrame:
    parts = []
    for path, col in SOURCES[ds]:
        d = pd.read_csv(path).rename(columns={col: "claim"})
        parts.append(d[["claim", "veracity_score", "analysis_text", "evidence"]])
    df = pd.concat(parts).drop_duplicates("claim")
    df = df[df["analysis_text"].notna()].reset_index(drop=True)
    return df


def load_module(name: str):
    import importlib
    return importlib.import_module(name)


# ---------- run ---------- #

def checkpoint_path(ds: str, metric: str) -> Path:
    return REPO / "data/experiments" / ds / f"e7_rejudge_{metric}.jsonl"


def read_done(path: Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get("error"):
                done[r["claim"]] = r
    return done


def cmd_run(args: argparse.Namespace) -> None:
    from ollama_common import OLLAMA_MODEL, can_reach_ollama  # noqa: E402
    model = args.model or os.environ.get("OLLAMA_MODEL") or OLLAMA_MODEL
    if not args.dry_run and not can_reach_ollama(args.base_url):
        raise SystemExit("Cannot reach the Ollama server. Start it (ollama serve) or set OLLAMA_BASE_URL.")
    datasets = list(SOURCES) if args.dataset == "all" else [args.dataset]
    metrics = list(METRICS) if args.metrics == "all" else args.metrics.split(",")
    modules = {m: load_module(METRICS[m][0]) for m in metrics}

    for ds in datasets:
        df = load_outputs(ds)
        if args.limit:
            df = df.head(args.limit)
        fmt = args.evidence_format or EVIDENCE_FORMAT_DEFAULT[ds]
        print(f"\n===== {ds}: {len(df)} outputs x {len(metrics)} metrics (model={model}, evidence format={fmt}) =====", flush=True)
        for metric in metrics:
            path = checkpoint_path(ds, metric)
            done = read_done(path)
            todo = df[~df["claim"].isin(done)]
            print(f"-- {metric}: {len(done)} done, {len(todo)} to do -> {path.relative_to(REPO)}", flush=True)
            if args.dry_run:
                row = todo.iloc[0] if len(todo) else df.iloc[0]
                ev = evidence_items(row["evidence"], fmt)
                print(f"   example: {len(ev)} evidence items; first item: {ev[0]['text'][:120] if ev else '(none)'}")
                continue
            lock = threading.Lock()
            fh = path.open("a", encoding="utf-8")
            field = METRICS[metric][1]
            module = modules[metric]

            def work(row: pd.Series) -> dict:
                # veracity_score as a string: the Table-5 runs read it from CSV as text, and the
                # internal-contradiction judge does `row.get("veracity_score") or ""` (float 0.0 would vanish)
                rec = {"claim": row["claim"], "analysis_text": row["analysis_text"], "veracity_score": str(row["veracity_score"])}
                ev = evidence_items(row["evidence"], fmt)
                res = module.run_variant(rec, ev, VARIANT_V1, model=model, base_url=args.base_url, timeout_s=args.timeout, attempts=3)
                val = res.get(field)
                try:
                    val = int(val)
                except Exception:
                    val = None
                return {"claim": row["claim"], "metric": metric, "value": val, "raw": str(res.get("raw", ""))[:300],
                        "error": res.get("error", "") or ("" if val is not None else "unparsed")}

            t0 = time.time(); n = 0; errs = 0
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(work, row) for _, row in todo.iterrows()]
                for f in as_completed(futs):
                    r = f.result(); n += 1; errs += bool(r["error"])
                    with lock:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush()
                    if n % 100 == 0:
                        rate = n / (time.time() - t0)
                        print(f"   {n}/{len(todo)}  errors={errs}  {rate:.2f} it/s  eta={((len(todo)-n)/rate)/60:.0f} min", flush=True)
            fh.close()
            print(f"   finished {metric}: {n} new, {errs} errors (re-run to retry errors)", flush=True)


# ---------- diagnose ---------- #

def cmd_diagnose(args: argparse.Namespace) -> None:
    """Evidence-reasoning flag on the two 100-claim samples under 2 prompts x 2 evidence formats."""
    from ollama_common import OLLAMA_MODEL, can_reach_ollama  # noqa: E402
    from src.output_layer.reasoning.evidence_reasoning_failure import judge_evidence_reasoning_failure_with_ollama  # noqa: E402
    model = args.model or os.environ.get("OLLAMA_MODEL") or OLLAMA_MODEL
    if not can_reach_ollama(args.base_url):
        raise SystemExit("Cannot reach the Ollama server.")
    fewshot = load_module(METRICS["evidence_reasoning_failure"][0])
    out_dir = REPO / "data/experiments/e7_diagnose"; out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds, sample_file, merged in [("covidfact", REPO / "data/sample_100.csv", RES / "covidfact/merged_per_claim.csv"),
                                    ("fever_4000", REPO / "data/sample_fever_100.csv", RES / "fever_4000/merged_per_claim.csv")]:
        s = pd.read_csv(sample_file); m = pd.read_csv(merged)
        src = load_outputs(ds)
        s["claim_l"] = s["claim"].str.strip().str.lower(); m["claim_l"] = m["claim"].str.strip().str.lower(); src["claim_l"] = src["claim"].str.strip().str.lower()
        s = s.drop(columns=[c for c in ("veracity_score", "analysis_text", "evidence") if c in s.columns])
        j = s.merge(m[["claim_l", "evidence_reasoning_failure"]], on="claim_l").merge(
            src[["claim_l", "evidence", "analysis_text", "veracity_score"]].rename(columns={"analysis_text": "analysis_full"}), on="claim_l")
        if args.limit:
            j = j.head(args.limit)
        print(f"\n===== diagnose {ds}: {len(j)} outputs =====", flush=True)
        for fmt in ("covid", "fever"):
            for prompt in ("production", "fewshot"):
                vals = []
                for _, r in j.iterrows():
                    ev = evidence_items(r["evidence"], fmt)
                    if prompt == "production":
                        ev_prod = [{"id": e["id"], "text": e["text"]} for e in ev]
                        try:
                            res = judge_evidence_reasoning_failure_with_ollama(reasoning=str(r["analysis_full"]), evidence=ev_prod, ollama_base_url=args.base_url, ollama_model=model, timeout_s=args.timeout)
                            v = int(res.get("phi_er", 0))
                        except Exception:
                            v = None
                    else:
                        rec = {"claim": r["claim"], "analysis_text": r["analysis_full"], "veracity_score": str(r["veracity_score"])}
                        res = fewshot.run_variant(rec, ev, VARIANT_V1, model=model, base_url=args.base_url, timeout_s=args.timeout)
                        try:
                            v = int(res.get("phi_er"))
                        except Exception:
                            v = None
                    vals.append(v)
                col = f"er_{prompt}_{fmt}"
                j[col] = vals
                ok = j[col].notna()
                a = j.loc[ok, "evidence_reasoning_failure"].astype(int); b = j.loc[ok, col].astype(int)
                rows.append({"dataset": ds, "prompt": prompt, "evidence": "first 5 + host (covid format)" if fmt == "covid" else "all items, bare (fever format)", "n": int(ok.sum()),
                             "flag_rate": b.mean(), "production_flag_rate": a.mean(), "agreement_with_production": (a == b).mean(), "kappa_vs_production": kappa(a, b)})
                print(rows[-1], flush=True)
        j.to_csv(out_dir / f"diagnose_{ds}.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "diagnose_summary.csv", index=False)
    print("\n", pd.DataFrame(rows).round(3).to_string(index=False))


def kappa(a: pd.Series, b: pd.Series) -> float:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if len(a) == 0:
        return float("nan")
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


# ---------- merge ---------- #

def cmd_merge(args: argparse.Namespace) -> None:
    datasets = list(SOURCES) if args.dataset == "all" else [args.dataset]
    summary = []
    for ds in datasets:
        merged_path = RES / ds / "merged_per_claim.csv"
        if not merged_path.exists():
            print(f"skip {ds}: no {merged_path}"); continue
        m = pd.read_csv(merged_path)
        for metric in METRICS:
            path = checkpoint_path(ds, metric)
            if not path.exists():
                print(f"  {ds}/{metric}: no checkpoint yet, keeping old values"); continue
            done = read_done(path)
            new = pd.Series({c: r["value"] for c, r in done.items()}, name="new")
            m[f"{metric}_v1"] = m[metric]
            m[metric] = m["claim"].map(new)
            both = m[[f"{metric}_v1", metric]].dropna()
            summary.append({"dataset": ds, "metric": metric, "n_rejudged": int(m[metric].notna().sum()), "n_missing": int(m[metric].isna().sum()),
                            "rate_v1": both[f"{metric}_v1"].mean(), "rate_v2": both[metric].mean(),
                            "agreement": (both[f"{metric}_v1"] == both[metric]).mean(), "kappa": kappa(both[f"{metric}_v1"], both[metric])})
        out = RES / ds / "merged_per_claim_v2.csv"
        m.to_csv(out, index=False)
        print(f"wrote {out.relative_to(REPO)}")
        # Section 5.3: failures among correct verdicts; Table 3: delta accuracy when flag fires
        if "correct_3way" in m:
            c = m[(m["correct_3way"] == True) & (m["label"] != "MISSING")]  # noqa: E712
            print(f"  §5.3 ({ds}, n_correct={len(c)}): " + "; ".join(f"{k}: v1 {100*c[f'{k}_v1'].mean():.1f}% -> v2 {100*c[k].mean():.1f}%" for k in METRICS if f"{k}_v1" in c))
            sr = m[m["label"].isin(["SUPPORTS", "REFUTES"])]
            print("  Table 3 deltas (binary acc, fired - not): " + "; ".join(
                f"{k}: v1 {sr[sr[f'{k}_v1']==1]['correct_binary_supref'].mean()-sr[sr[f'{k}_v1']==0]['correct_binary_supref'].mean():+.2f} -> v2 "
                f"{sr[sr[k]==1]['correct_binary_supref'].mean()-sr[sr[k]==0]['correct_binary_supref'].mean():+.2f}" for k in METRICS if f"{k}_v1" in sr and sr[k].notna().any()))
    s = pd.DataFrame(summary)
    if len(s):
        (RES / "cross_dataset").mkdir(exist_ok=True)
        s.to_csv(RES / "cross_dataset/e7_rejudge_summary.csv", index=False)
        print("\n", s.round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "diagnose", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", default="all", choices=["all"] + list(SOURCES))
        p.add_argument("--metrics", default="all", help="comma-separated subset of: " + ",".join(METRICS))
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--evidence-format", default=None, choices=["covid", "fever"],
                       help="override the per-dataset default (covidfact: covid = first 5 items + host; others: fever = all items, bare)")
        p.add_argument("--model", default=None)
        p.add_argument("--base-url", default=None)
        p.add_argument("--timeout", type=float, default=120.0)
        p.add_argument("--limit", type=int, default=0, help="only the first N outputs (testing)")
        p.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    {"run": cmd_run, "diagnose": cmd_diagnose, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
