"""
benchmark_extra.py
Two additional benchmarks, written to SEPARATE task files so that
data/tasks.json (and every result already produced from it) is untouched.

  data/tasks_tree.json    BALANCED-TREE composition
  data/tasks_mchain.json  MAGNITUDE-CONTROLLED chains with random operator order

WHY TREES
---------
Chain items need k operations applied one after another: sequential depth = k.
A balanced tree with the same operations has sequential depth ~ log2(n+1):

    tree_3  (a + b) * (c + d)                      3 ops, depth 2
    tree_4  ((a + b) * (c + d)) - e                4 ops, depth 3
    tree_5  ((a + b) * (c + d)) - (e * f)          5 ops, depth 3

The operation MULTISET of tree_k is identical to the main chain depth_k
({+,+,*} / {+,+,*,-} / {+,+,*,-,*}), so the operation-aware compounding
prediction is the same number for tree_k and depth_k. Any difference in
measured accuracy is therefore attributable to STRUCTURE, not to which
operations are involved or how many.

    If failure tracks operation count  -> tree_k  ~ depth_k
    If failure tracks sequential depth -> tree_k  ~ depth_(tree depth)
    Caveat: a tree holds TWO intermediate values at once, so it may be worse
    than both. The analysis reports that outcome separately.

WHY MAGNITUDE-CONTROLLED CHAINS
-------------------------------
In the main benchmark answers grow with depth (median 23.5 at k=1, 415.5 at
k=5), so depth is confounded with magnitude. Here every intermediate value and
the answer lie in [1, 99], and the operator ORDER is shuffled per item (the
operation multiset per tier is kept equal to the main chain's, so per-tier
difficulty stays comparable).

STEP-MATCHED SINGLE-STEP TIERS
------------------------------
Per-operation accuracy must be measured at the same magnitudes the chains use,
or the compounding prediction is biased. Each benchmark therefore includes
single-step tiers (<prefix>_single_add / _sub / _mult) sampled from the actual
steps of its own items.

Every generator rejects any item whose final answer equals an exemplar answer
(5, 90, 153), so the exemplar-collision problem of the main benchmark
cannot recur. validate() re-checks this independently.

Usage:
    python benchmark_extra.py                # generate both files
    python benchmark_extra.py --check        # re-validate existing files
    python benchmark_extra.py --per_tier 50
"""

import json
import argparse
import statistics
from pathlib import Path

import random as _random

from benchmark import FEWSHOT_EXEMPLARS

DATA_DIR = Path(__file__).parent / "data"
TREE_PATH = DATA_DIR / "tasks_tree.json"
MCHAIN_PATH = DATA_DIR / "tasks_mchain.json"
MAIN_PATH = DATA_DIR / "tasks.json"

TREE_SEED = 20271
MCHAIN_SEED = 20272

FORBIDDEN_ANSWERS = {int(a) for _, a in FEWSHOT_EXEMPLARS}   # {5, 90, 153}
SYM = {"add": "+", "sub": "-", "mult": "*"}
APPLY = {"add": lambda x, y: x + y,
         "sub": lambda x, y: x - y,
         "mult": lambda x, y: x * y}

# Operation multiset of the main chain tiers depth_1..depth_5 (see benchmark.py)
MAIN_CHAIN_OPS = ["add", "mult", "add", "sub", "mult"]

TREE_MAX_VALUE = 500
MCHAIN_MAX_VALUE = 99
TREE_DEPTH = {3: 2, 4: 3, 5: 3}


class Rng:
    def __init__(self, seed):
        self._r = _random.Random(seed)

    def randint(self, lo, hi):
        return self._r.randint(lo, hi)

    def permutation(self, items):
        items = list(items)
        for i in range(len(items) - 1, 0, -1):
            j = self.randint(0, i)
            items[i], items[j] = items[j], items[i]
        return items


def render(node, top=True):
    if isinstance(node, int):
        return str(node)
    op, l, r = node
    s = f"{render(l, False)} {SYM[op]} {render(r, False)}"
    return s if top else f"({s})"


def evaluate(node, steps):
    if isinstance(node, int):
        return node
    op, l, r = node
    lv = evaluate(l, steps)
    rv = evaluate(r, steps)
    val = APPLY[op](lv, rv)
    steps.append((lv, op, rv, val))
    return val


def height(node):
    if isinstance(node, int):
        return 0
    return 1 + max(height(node[1]), height(node[2]))


def make_item(item_id, tier, axis, node):
    steps = []
    answer = evaluate(node, steps)
    return {
        "id": item_id,
        "tier": tier,
        "axis": axis,
        "expression": render(node),
        "answer": str(answer),
        "num_steps": len(steps),
        "depth": height(node),
        "operations": [s[1] for s in steps],
        "steps": [[f"{l} {SYM[op]} {r}", str(v)] for l, op, r, v in steps],
        "step_triples": [[l, SYM[op], r, v] for l, op, r, v in steps],
        "intermediates": [s[3] for s in steps[:-1]],
        "held_out": False,
    }


TREE_SHAPES = {
    3: lambda v: ("mult", ("add", v[0], v[1]), ("add", v[2], v[3])),
    4: lambda v: ("sub", ("mult", ("add", v[0], v[1]), ("add", v[2], v[3])), v[4]),
    5: lambda v: ("sub", ("mult", ("add", v[0], v[1]), ("add", v[2], v[3])),
                  ("mult", v[4], v[5])),
}
TREE_RANGES = {
    3: [(2, 20), (2, 20), (2, 5), (2, 5)],
    4: [(2, 20), (2, 20), (2, 5), (2, 5), (2, 20)],
    5: [(2, 20), (2, 20), (2, 5), (2, 5), (2, 12), (2, 5)],
}


def make_tree_tier(n_ops, n, rng):
    items, seen, tries = [], set(), 0
    while len(items) < n:
        tries += 1
        if tries > 100000:
            raise RuntimeError(f"tree_{n_ops}: could not generate {n} unique items")
        leaves = [rng.randint(lo, hi) for lo, hi in TREE_RANGES[n_ops]]
        node = TREE_SHAPES[n_ops](leaves)
        item = make_item(f"tree_{n_ops}_{len(items):02d}", f"tree_{n_ops}",
                         "tree_depth", node)
        ans = int(item["answer"])
        values = [s[3] for s in item["step_triples"]]
        if ans < 1 or ans in FORBIDDEN_ANSWERS:
            continue
        if max(values) > TREE_MAX_VALUE or min(values) < 1:
            continue
        if item["expression"] in seen:
            continue
        seen.add(item["expression"])
        items.append(item)
    return items


def _mchain_try(k, rng):
    ops = rng.permutation(MAIN_CHAIN_OPS[:k])
    acc = rng.randint(2, 30)
    node = acc
    for op in ops:
        if op == "add":
            x = rng.randint(2, 25)
        elif op == "sub":
            if acc < 3:
                return None
            x = rng.randint(2, min(25, acc - 1))
        else:
            cap = min(5, MCHAIN_MAX_VALUE // acc)
            if cap < 2:
                return None
            x = rng.randint(2, cap)
        acc = APPLY[op](acc, x)
        if acc < 1 or acc > MCHAIN_MAX_VALUE:
            return None
        node = (op, node, x)
    return node


def make_mchain_tier(k, n, rng):
    items, seen, tries = [], set(), 0
    while len(items) < n:
        tries += 1
        if tries > 200000:
            raise RuntimeError(f"mchain_{k}: could not generate {n} unique items")
        node = _mchain_try(k, rng)
        if node is None:
            continue
        item = make_item(f"mchain_{k}_{len(items):02d}", f"mchain_{k}",
                         "magnitude_controlled_chain", node)
        if int(item["answer"]) in FORBIDDEN_ANSWERS:
            continue
        if item["expression"] in seen:
            continue
        seen.add(item["expression"])
        items.append(item)
    return items


def step_matched_singles(items, prefix, per_op, rng):
    sym_to_op = {v: k for k, v in SYM.items()}
    pools = {op: [] for op in SYM}
    seen = set()
    for it in items:
        for l, sym, r, v in it["step_triples"]:
            key = (l, sym, r)
            if key in seen or v in FORBIDDEN_ANSWERS or v < 1:
                continue
            seen.add(key)
            pools[sym_to_op[sym]].append(key)

    out = []
    for op in ["add", "sub", "mult"]:
        pool = pools[op]
        if len(pool) < per_op:
            raise RuntimeError(f"{prefix}: only {len(pool)} distinct '{op}' steps "
                               f"available, need {per_op}")
        order = rng.permutation(range(len(pool)))[:per_op]
        for i, idx in enumerate(order):
            l, sym, r = pool[idx]
            val = APPLY[op](l, r)
            expr = f"{l} {sym} {r}"
            out.append({
                "id": f"{prefix}_single_{op}_{i:02d}",
                "tier": f"{prefix}_single_{op}",
                "axis": "single_step_matched",
                "expression": expr,
                "answer": str(val),
                "num_steps": 1,
                "depth": 1,
                "operations": [op],
                "steps": [[expr, str(val)]],
                "step_triples": [[l, sym, r, val]],
                "intermediates": [],
                "held_out": False,
            })
    return out


def build_tree(per_tier):
    rng = Rng(TREE_SEED)
    tasks = []
    for n_ops in (3, 4, 5):
        tasks += make_tree_tier(n_ops, per_tier, rng)
    tasks += step_matched_singles(tasks, "tree", per_tier, rng)
    return tasks


def build_mchain(per_tier):
    rng = Rng(MCHAIN_SEED)
    tasks = []
    for k in (2, 3, 4, 5):
        tasks += make_mchain_tier(k, per_tier, rng)
    tasks += step_matched_singles(tasks, "mchain", per_tier, rng)
    return tasks


def validate(tasks, label):
    errors, ids, per_tier_expr = [], set(), {}
    for t in tasks:
        tid = t["id"]
        if tid in ids:
            errors.append(f"{tid}: duplicate id")
        ids.add(tid)
        try:
            val = eval(t["expression"])
        except Exception as exc:
            errors.append(f"{tid}: cannot evaluate ({exc})")
            continue
        if str(val) != t["answer"]:
            errors.append(f"{tid}: answer {t['answer']} != recomputed {val}")
        if val in FORBIDDEN_ANSWERS:
            errors.append(f"{tid}: answer {val} equals an exemplar answer")
        n_ops = sum(t["expression"].count(o) for o in ("+", "*", " - "))
        if n_ops != t["num_steps"]:
            errors.append(f"{tid}: num_steps {t['num_steps']} != operators {n_ops}")
        trip = t["step_triples"]
        if len(trip) != t["num_steps"] or len(t["steps"]) != t["num_steps"]:
            errors.append(f"{tid}: steps/triples length != num_steps")
        sym_to_op = {v: k for k, v in SYM.items()}
        for l, sym, r, v in trip:
            if APPLY[sym_to_op[sym]](l, r) != v:
                errors.append(f"{tid}: step {l} {sym} {r} != {v}")
        if trip and trip[-1][3] != val:
            errors.append(f"{tid}: last step value != answer")
        if [s[3] for s in trip[:-1]] != t["intermediates"]:
            errors.append(f"{tid}: intermediates mismatch")
        per_tier_expr.setdefault(t["tier"], []).append(t["expression"])

        tier = t["tier"]
        if tier.startswith("tree_") and "single" not in tier:
            n = int(tier.split("_")[1])
            expected_ops = sorted(MAIN_CHAIN_OPS[:n])
            if sorted(t["operations"]) != expected_ops:
                errors.append(f"{tid}: operation multiset {sorted(t['operations'])} "
                              f"!= main chain {expected_ops}")
            if t["depth"] != TREE_DEPTH[n]:
                errors.append(f"{tid}: depth {t['depth']} != {TREE_DEPTH[n]}")
            if max(v for *_, v in trip) > TREE_MAX_VALUE:
                errors.append(f"{tid}: value above {TREE_MAX_VALUE}")
        if tier.startswith("mchain_") and "single" not in tier:
            k = int(tier.split("_")[1])
            if sorted(t["operations"]) != sorted(MAIN_CHAIN_OPS[:k]):
                errors.append(f"{tid}: operation multiset differs from main chain")
            if t["depth"] != k:
                errors.append(f"{tid}: depth {t['depth']} != {k}")
            if any(not (1 <= v <= MCHAIN_MAX_VALUE) for *_, v in trip):
                errors.append(f"{tid}: a value is outside [1, {MCHAIN_MAX_VALUE}]")

    for tier, exprs in per_tier_expr.items():
        if len(set(exprs)) != len(exprs):
            errors.append(f"{tier}: duplicate expressions")
    return errors


def report(tasks, label):
    print(f"\n{label}: {len(tasks)} tasks")
    tiers = {}
    for t in tasks:
        tiers.setdefault(t["tier"], []).append(t)
    for tier, items in tiers.items():
        answers = [int(t["answer"]) for t in items]
        line = (f"  {tier:<18} n={len(items):<3} answer median={statistics.median(answers):>6.1f}"
                f" max={max(answers):>5}")
        if "single" not in tier:
            line += f"  depth={items[0]['depth']}"
        print(line)


def reference_main_stats():
    if not MAIN_PATH.exists():
        return
    tasks = json.loads(MAIN_PATH.read_text())
    print("\nReference - main benchmark chain tiers (for the magnitude comparison):")
    for k in range(1, 6):
        ans = [int(t["answer"]) for t in tasks if t["tier"] == f"depth_{k}"]
        if ans:
            print(f"  depth_{k:<12} n={len(ans):<3} answer median={statistics.median(ans):>6.1f}"
                  f" max={max(ans):>5}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--per_tier", type=int, default=50)
    args = ap.parse_args()

    if args.check:
        built = [(TREE_PATH, json.loads(TREE_PATH.read_text()), "tree"),
                 (MCHAIN_PATH, json.loads(MCHAIN_PATH.read_text()), "mchain")]
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        built = [(TREE_PATH, build_tree(args.per_tier), "tree"),
                 (MCHAIN_PATH, build_mchain(args.per_tier), "mchain")]

    failed = False
    for path, tasks, label in built:
        errs = validate(tasks, label)
        if errs:
            failed = True
            print(f"VALIDATION FAILED for {label}: {len(errs)} problem(s)")
            for e in errs[:20]:
                print("  ", e)
            continue
        if not args.check:
            path.write_text(json.dumps(tasks, indent=2))
            print(f"Wrote {path}")
        report(tasks, label)
        print(f"  all {len(tasks)} items validated (answers, steps, exemplar-collision, "
              f"magnitude, operation multiset)")
    reference_main_stats()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
