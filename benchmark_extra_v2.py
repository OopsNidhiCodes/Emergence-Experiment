"""
benchmark_extra.py  (v2: ADDITIONS ONLY; never overwrites the preregistered files)

The preregistered files data/tasks_tree.json and data/tasks_mchain.json come
from the first version of this script (commit "Preregister tree and mchain
benchmarks"). THIS version does not write or modify them. It writes:

  data/tasks_treemix.json    BALANCED TREES, three templates per tier, main-
                             benchmark magnitudes (tiers treemix_3/4/5)
  data/tasks_treesmall.json  BALANCED TREES, three templates per tier, every
                             value in [1, 99] (tiers treesm_3/4/5)

Both are post-hoc robustness checks, added after early Pythia results had been
seen; report them as such (dated deviations note in the preregistration).

TEMPLATES (items spread evenly; recorded in each item's "template" field)
    n=3  A (a+b)*(c+d)        B (a*b)+(c+d)          C (a+b)+(c*d)
    n=4  A ((a+b)*(c+d))-e    B ((a+b)*(c-d))+e      C ((a*b)+(c+d))-e
    n=5  A ((a+b)*(c+d))-(e*f)  B ((a+b)*(c-d))+(e*f)  C ((a*b)-(c+d))+(e*f)
Every template keeps the operation multiset of main chain depth_n and the tree
depth (2, 3, 3); validate() enforces both.

COMPARISONS
    treemix_n  vs main depth_n   same operations, main-benchmark magnitudes
    treesm_n   vs mchain_n       same operations, same magnitudes ([1,99]);
                                 only STRUCTURE (tree vs chain) differs
    treemix_n  vs tree_n         does the result depend on the single template?

Every generator rejects any item whose answer equals an exemplar answer
(5, 90, 153). Singles tiers (<prefix>_single_add/sub/mult) are step-matched.

Usage:
    python benchmark_extra.py                # write treemix + treesmall
    python benchmark_extra.py --check        # validate every existing file,
                                             # including the preregistered v1 files
    python benchmark_extra.py --per_tier 50
"""

import re
import json
import argparse
import statistics
from pathlib import Path

import random as _random

from benchmark import FEWSHOT_EXEMPLARS

DATA_DIR = Path(__file__).parent / "data"
TREE_PATH = DATA_DIR / "tasks_tree.json"
TREEMIX_PATH = DATA_DIR / "tasks_treemix.json"
TREESM_PATH = DATA_DIR / "tasks_treesmall.json"
MCHAIN_PATH = DATA_DIR / "tasks_mchain.json"
MAIN_PATH = DATA_DIR / "tasks.json"

TREE_SEED = 20271
MCHAIN_SEED = 20272
TREESM_SEED = 20274
TREEMIX_SEED = 20275

FORBIDDEN_ANSWERS = {int(a) for _, a in FEWSHOT_EXEMPLARS}   # {5, 90, 153}
SYM = {"add": "+", "sub": "-", "mult": "*"}
APPLY = {"add": lambda x, y: x + y,
         "sub": lambda x, y: x - y,
         "mult": lambda x, y: x * y}

# Operation multiset of the main chain tiers depth_1..depth_5 (see benchmark.py)
MAIN_CHAIN_OPS = ["add", "mult", "add", "sub", "mult"]

TREE_MAX_VALUE = 500
TREESM_MAX_VALUE = 99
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


# ---------------------------------------------------------------- trees
# Each template: (name, shape(v) -> node). All templates of a tier have the
# operation multiset of main chain depth_n and the same tree height.
def _add(a, b): return ("add", a, b)
def _sub(a, b): return ("sub", a, b)
def _mul(a, b): return ("mult", a, b)


TREE_TEMPLATES = {
    3: [
        ("A", lambda v: _mul(_add(v[0], v[1]), _add(v[2], v[3]))),
        ("B", lambda v: _add(_mul(v[0], v[1]), _add(v[2], v[3]))),
        ("C", lambda v: _add(_add(v[0], v[1]), _mul(v[2], v[3]))),
    ],
    4: [
        ("A", lambda v: _sub(_mul(_add(v[0], v[1]), _add(v[2], v[3])), v[4])),
        ("B", lambda v: _add(_mul(_add(v[0], v[1]), _sub(v[2], v[3])), v[4])),
        ("C", lambda v: _sub(_add(_mul(v[0], v[1]), _add(v[2], v[3])), v[4])),
    ],
    5: [
        ("A", lambda v: _sub(_mul(_add(v[0], v[1]), _add(v[2], v[3])), _mul(v[4], v[5]))),
        ("B", lambda v: _add(_mul(_add(v[0], v[1]), _sub(v[2], v[3])), _mul(v[4], v[5]))),
        ("C", lambda v: _add(_sub(_mul(v[0], v[1]), _add(v[2], v[3])), _mul(v[4], v[5]))),
    ],
}

# Leaf ranges per template, main-benchmark magnitudes (values up to 500).
TREE_RANGES = {
    3: {"A": [(2, 20), (2, 20), (2, 5), (2, 5)],
        "B": [(2, 20), (2, 5), (2, 20), (2, 20)],
        "C": [(2, 20), (2, 20), (2, 20), (2, 5)]},
    4: {"A": [(2, 20), (2, 20), (2, 5), (2, 5), (2, 20)],
        "B": [(2, 20), (2, 20), (6, 12), (2, 5), (2, 20)],
        "C": [(2, 20), (2, 5), (2, 20), (2, 20), (2, 20)]},
    5: {"A": [(2, 20), (2, 20), (2, 5), (2, 5), (2, 12), (2, 5)],
        "B": [(2, 20), (2, 20), (6, 12), (2, 5), (2, 12), (2, 5)],
        "C": [(5, 20), (2, 5), (2, 20), (2, 20), (2, 12), (2, 5)]},
}

# Leaf ranges per template, small magnitudes (every value in [1, 99]).
TREESM_RANGES = {
    3: {"A": [(2, 9), (2, 9), (2, 4), (2, 4)],
        "B": [(2, 9), (2, 5), (2, 20), (2, 20)],
        "C": [(2, 20), (2, 20), (2, 9), (2, 5)]},
    4: {"A": [(2, 9), (2, 9), (2, 4), (2, 4), (2, 20)],
        "B": [(2, 9), (2, 9), (4, 9), (2, 4), (2, 20)],
        "C": [(2, 9), (2, 5), (2, 20), (2, 20), (2, 20)]},
    5: {"A": [(2, 9), (2, 9), (2, 4), (2, 4), (2, 9), (2, 5)],
        "B": [(2, 9), (2, 9), (4, 9), (2, 4), (2, 9), (2, 5)],
        "C": [(3, 9), (2, 5), (2, 20), (2, 20), (2, 9), (2, 5)]},
}


def make_tree_tier(n_ops, n, rng, prefix, ranges, max_value):
    """n items, templates used round-robin so counts are balanced."""
    templates = TREE_TEMPLATES[n_ops]
    items, seen, tries = [], set(), 0
    tier = f"{prefix}_{n_ops}"
    while len(items) < n:
        name, shape = templates[len(items) % len(templates)]
        tries += 1
        if tries > 500000:
            raise RuntimeError(f"{tier}: could not generate {n} unique items")
        leaves = [rng.randint(lo, hi) for lo, hi in ranges[n_ops][name]]
        item = make_item(f"{tier}_{len(items):02d}", tier, "tree_depth",
                         shape(leaves))
        item["template"] = name
        ans = int(item["answer"])
        values = [s[3] for s in item["step_triples"]]
        if ans < 1 or ans in FORBIDDEN_ANSWERS:
            continue
        if max(values) > max_value or min(values) < 1:
            continue
        if item["expression"] in seen:
            continue
        seen.add(item["expression"])
        items.append(item)
    return items


# --------------------------------------------------------- mchain (unchanged)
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


def build_treemix(per_tier):
    rng = Rng(TREEMIX_SEED)
    tasks = []
    for n_ops in (3, 4, 5):
        tasks += make_tree_tier(n_ops, per_tier, rng, "treemix", TREE_RANGES,
                                TREE_MAX_VALUE)
    tasks += step_matched_singles(tasks, "treemix", per_tier, rng)
    return tasks


def build_treesmall(per_tier):
    rng = Rng(TREESM_SEED)
    tasks = []
    for n_ops in (3, 4, 5):
        tasks += make_tree_tier(n_ops, per_tier, rng, "treesm", TREESM_RANGES,
                                TREESM_MAX_VALUE)
    tasks += step_matched_singles(tasks, "treesm", per_tier, rng)
    return tasks


def build_mchain(per_tier):
    rng = Rng(MCHAIN_SEED)
    tasks = []
    for k in (2, 3, 4, 5):
        tasks += make_mchain_tier(k, per_tier, rng)
    tasks += step_matched_singles(tasks, "mchain", per_tier, rng)
    return tasks


_TREE_TIER = re.compile(r"^(tree|treemix|treesm)_(\d)$")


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
        m = _TREE_TIER.match(tier)
        if m:
            prefix, n = m.group(1), int(m.group(2))
            cap = TREESM_MAX_VALUE if prefix == "treesm" else TREE_MAX_VALUE
            if sorted(t["operations"]) != sorted(MAIN_CHAIN_OPS[:n]):
                errors.append(f"{tid}: operation multiset {sorted(t['operations'])} "
                              f"!= main chain {sorted(MAIN_CHAIN_OPS[:n])}")
            if t["depth"] != TREE_DEPTH[n]:
                errors.append(f"{tid}: depth {t['depth']} != {TREE_DEPTH[n]}")
            vals = [v for *_, v in trip]
            if max(vals) > cap or min(vals) < 1:
                errors.append(f"{tid}: a value is outside [1, {cap}]")
            if prefix != "tree" and t.get("template") not in ("A", "B", "C"):
                errors.append(f"{tid}: missing template label")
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
            tmpl = {}
            for t in items:
                if "template" in t:
                    tmpl[t["template"]] = tmpl.get(t["template"], 0) + 1
            if tmpl:
                line += f"  templates={tmpl}"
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
        files = [(TREE_PATH, "tree (preregistered v1)"), (TREEMIX_PATH, "treemix"),
                 (TREESM_PATH, "treesmall"), (MCHAIN_PATH, "mchain (preregistered)")]
        built = [(p, json.loads(p.read_text()), lab) for p, lab in files if p.exists()]
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        built = [(TREEMIX_PATH, build_treemix(args.per_tier), "treemix"),
                 (TREESM_PATH, build_treesmall(args.per_tier), "treesmall")]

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
              f"magnitude, operation multiset, tree depth, templates)")
    reference_main_stats()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
