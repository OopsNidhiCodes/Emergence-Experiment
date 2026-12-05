"""
analysis_extra.py
Analyses for the additional benchmarks produced by benchmark_extra.py.
Reads results/scored_outputs.jsonl (run scoring.py first). Prints tables; it
writes nothing.

  A. Accuracy per tier and model, with 95% Wilson intervals
  B. TREES vs CHAINS  (does failure track operation count or sequential depth?)
  C. Operation-aware compounding test on each new benchmark, with per-
     operation accuracy measured on that benchmark's own step-matched
     single-step tiers
  D. MAGNITUDE-CONTROLLED chains vs the main chains at the same k

The verdict rules below are the ones written in PREREGISTRATION_extra.md.
Do not change them after seeing results.

Usage:
    python analysis_extra.py --shots 3
    python analysis_extra.py --shots 3 --scratchpad
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict

from analysis import wilson_ci, MODEL_SIZE_MAP

SCORED_PATH = Path(__file__).parent / "results" / "scored_outputs.jsonl"

# tree_n has the same operation multiset as main chain depth_n, but the
# sequential depth of the tree is smaller:
TREE_TO_CHAIN_SAME_OPS = {3: "depth_3", 4: "depth_4", 5: "depth_5"}
TREE_TO_CHAIN_SAME_DEPTH = {3: "depth_2", 4: "depth_3", 5: "depth_3"}


def load(shots, scratchpad):
    if not SCORED_PATH.exists():
        raise SystemExit(f"No scored outputs at {SCORED_PATH}. Run scoring.py first.")
    counts = defaultdict(lambda: [0, 0])          # (model, bench, tier) -> [correct, n]
    ops = defaultdict(list)                       # (model, bench, tier) -> [operations,...]
    for line in SCORED_PATH.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("shots") != shots or bool(r.get("scratchpad")) != scratchpad:
            continue
        key = (r["model"], r.get("benchmark", "main"), r["tier"])
        counts[key][0] += r["exact_match"]
        counts[key][1] += 1
        if r.get("operations"):
            ops[key].append(r["operations"])
    if not counts:
        raise SystemExit("No rows match --shots / --scratchpad.")
    return counts, ops


def model_order(models):
    return sorted(models, key=lambda m: (MODEL_SIZE_MAP.get(m, 1e99), m))


def get(counts, model, bench, tier):
    """-> (accuracy, (lo, hi), n) or None if the cell has no rows."""
    c, n = counts.get((model, bench, tier), (0, 0))
    if n == 0:
        return None
    return c / n, wilson_ci(c, n), n


def overlap(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def fmt(cell):
    if cell is None:
        return "   n/a          "
    a, (lo, hi), n = cell
    return f"{a:5.2f} [{lo:.2f},{hi:.2f}]"


def short(m):
    return m.split("/")[-1]


# ---------------- A ----------------

def table_accuracy(counts):
    print("=" * 78)
    print("A. ACCURACY BY TIER (95% Wilson CIs)")
    print("=" * 78)
    benches = sorted({b for (_, b, _) in counts})
    models = model_order({m for (m, _, _) in counts})
    for bench in benches:
        tiers = sorted({t for (_, b, t) in counts if b == bench},
                       key=lambda t: (("single" in t), t))
        print(f"\n  benchmark: {bench}")
        print(f"  {'model':<24}" + "".join(f"{t[-18:]:>19}" for t in tiers))
        for m in models:
            cells = [get(counts, m, bench, t) for t in tiers]
            if all(c is None for c in cells):
                continue
            print(f"  {short(m):<24}" + "".join(f"{fmt(c):>19}" for c in cells))


# ---------------- B ----------------

def trees_vs_chains(counts):
    print("\n" + "=" * 78)
    print("B. TREES vs CHAINS  (same operations; tree has smaller sequential depth)")
    print("=" * 78)
    print("  tree_n uses the same operation multiset as chain depth_n, so the")
    print("  compounding prediction is identical. Verdict rule (pre-registered):")
    print("    chain CIs overlap            -> uninformative (the chains do not separate)")
    print("    tree overlaps same-OPS chain only    -> ops-like   (failure tracks op count)")
    print("    tree overlaps same-DEPTH chain only  -> depth-like (failure tracks depth)")
    print("    tree below both chains (no overlap)  -> worse than both")
    print("    tree above both chains (no overlap)  -> better than both")
    print("    otherwise                            -> inconclusive\n")

    models = model_order({m for (m, b, _) in counts if b == "tree"})
    tally = defaultdict(lambda: defaultdict(int))
    for m in models:
        print(f"  {short(m)}")
        print(f"    {'tree':<7}{'tree acc':>17}{'same-ops chain':>22}{'same-depth chain':>22}  verdict")
        for n in (3, 4, 5):
            T = get(counts, m, "tree", f"tree_{n}")
            Cops = get(counts, m, "main", TREE_TO_CHAIN_SAME_OPS[n])
            Cdep = get(counts, m, "main", TREE_TO_CHAIN_SAME_DEPTH[n])
            if T is None or Cops is None or Cdep is None:
                continue
            t_ci, o_ci, d_ci = T[1], Cops[1], Cdep[1]
            if overlap(o_ci, d_ci):
                verdict = "uninformative"
            elif overlap(t_ci, o_ci) and not overlap(t_ci, d_ci):
                verdict = "ops-like"
            elif overlap(t_ci, d_ci) and not overlap(t_ci, o_ci):
                verdict = "depth-like"
            elif not overlap(t_ci, o_ci) and not overlap(t_ci, d_ci):
                if t_ci[1] < min(o_ci[0], d_ci[0]):
                    verdict = "worse than both"
                elif t_ci[0] > max(o_ci[1], d_ci[1]):
                    verdict = "better than both"
                else:
                    verdict = "inconclusive"
            else:
                verdict = "inconclusive"
            tally[m][verdict] += 1
            print(f"    tree_{n:<2}{fmt(T):>17}{fmt(Cops):>22}{fmt(Cdep):>22}  {verdict}")
        print()
    if not models:
        print("  (no tree results found - run inference.py with --tasks data/tasks_tree.json)")
    print("  Note: tree_5 vs chain depth_5 is not magnitude-matched (chain_5 answers are")
    print("  ~3x larger); read that row with care.")
    return tally


# ---------------- C ----------------

def compounding(counts, ops, bench, prefix, tiers):
    print("\n" + "=" * 78)
    print(f"C. OPERATION-AWARE COMPOUNDING TEST - benchmark '{bench}'")
    print("=" * 78)
    print(f"  Per-operation accuracy comes from the '{prefix}_single_*' tiers (same")
    print("  magnitudes as the composed items). Prediction = mean over items of the")
    print("  product of p_op along each item's own operations.\n")
    models = model_order({m for (m, b, _) in counts if b == bench})
    rows = []
    for m in models:
        p = {}
        for op in ("add", "sub", "mult"):
            cell = get(counts, m, bench, f"{prefix}_single_{op}")
            if cell is not None:
                p[op] = cell[0]
        if len(p) < 3:
            continue
        print(f"  {short(m)}   p_add={p['add']:.2f}  p_sub={p['sub']:.2f}  p_mult={p['mult']:.2f}")
        print(f"    {'tier':<10}{'predicted':>10}{'measured':>10}{'resid':>8}   95% CI        in CI?")
        for tier in tiers:
            cell = get(counts, m, bench, tier)
            op_lists = ops.get((m, bench, tier))
            if cell is None or not op_lists:
                continue
            preds = []
            for ol in op_lists:
                q = 1.0
                for op in ol:
                    q *= p[op]
                preds.append(q)
            pred = sum(preds) / len(preds)
            a, (lo, hi), n = cell
            inside = lo <= pred <= hi
            rows.append((a - pred, inside))
            print(f"    {tier:<10}{pred:>10.3f}{a:>10.3f}{a - pred:>+8.3f}   [{lo:.2f},{hi:.2f}]   "
                  f"{'yes' if inside else 'NO'}")
        print()
    if rows:
        mae = sum(abs(r) for r, _ in rows) / len(rows)
        cov = sum(1 for _, i in rows if i) / len(rows)
        print(f"  Summary ({bench}): mean |residual| = {mae:.3f}; prediction inside the 95% "
              f"CI in {cov:.0%} of {len(rows)} cells")
        print("  (main-benchmark decision rule: accept compounding only if mean |residual| < 0.05 "
              "and coverage >= 70%)")


# ---------------- D ----------------

def mchain_vs_main(counts):
    print("\n" + "=" * 78)
    print("D. MAGNITUDE-CONTROLLED CHAINS vs MAIN CHAINS (same k)")
    print("=" * 78)
    print("  If the main-benchmark failure were a magnitude artifact, mchain_k would be")
    print("  clearly ABOVE depth_k. Verdict: 'higher' = mchain CI lies entirely above the main")
    print("  CI; 'lower' = entirely below; 'similar' = the CIs overlap.\n")
    models = model_order({m for (m, b, _) in counts if b == "mchain"})
    for m in models:
        print(f"  {short(m)}")
        print(f"    {'k':<4}{'main chain':>18}{'mchain':>18}   verdict")
        for k in (2, 3, 4, 5):
            A = get(counts, m, "main", f"depth_{k}")
            B = get(counts, m, "mchain", f"mchain_{k}")
            if A is None or B is None:
                continue
            if B[1][0] > A[1][1]:
                v = "higher"
            elif B[1][1] < A[1][0]:
                v = "lower"
            else:
                v = "similar"
            print(f"    {k:<4}{fmt(A):>18}{fmt(B):>18}   {v}")
        print()
    if not models:
        print("  (no mchain results found - run inference.py with --tasks data/tasks_mchain.json)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--scratchpad", action="store_true",
                    help="analyse scratchpad rows instead of standard rows")
    args = ap.parse_args()

    counts, ops = load(args.shots, args.scratchpad)
    cond = "scratchpad" if args.scratchpad else "standard"
    print(f"Condition: shots={args.shots}, {cond}\n")
    table_accuracy(counts)
    trees_vs_chains(counts)
    if any(b == "tree" for (_, b, _) in counts):
        compounding(counts, ops, "tree", "tree", ["tree_3", "tree_4", "tree_5"])
    if any(b == "mchain" for (_, b, _) in counts):
        compounding(counts, ops, "mchain", "mchain",
                    ["mchain_2", "mchain_3", "mchain_4", "mchain_5"])
    mchain_vs_main(counts)


if __name__ == "__main__":
    main()
