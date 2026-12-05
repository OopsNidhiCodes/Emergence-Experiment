"""
benchmark_strings.py
Third benchmark: chained STRING operations (non-arithmetic domain check).
Writes data/tasks_strings.json only; data/tasks.json and the other task
files are never touched.

DESIGN
------
* Five length-preserving operations, so string length does not change with
  depth (the string analogue of the magnitude control in tasks_mchain.json):
      reverse         abcdefg -> gfedcba
      rotl            abcdefg -> bcdefga   (first letter moved to the end)
      upper           abcdefg -> ABCDEFG
      swap_ends       abcdefg -> gbcdefa
      swap_first_two  abcdefg -> bacdefg
* Chain tiers str_2..str_5: k DISTINCT operations in random order, nested
  inside-out like the arithmetic chains, e.g.  upper(reverse(rotl(abcdefg))).
  At k=5 every item uses all five operations (shuffled), so the operation
  multiset is identical across items within a tier.
* Single-step tiers str_single_<op> (n per operation) give the per-operation
  accuracy needed for the operation-aware compounding prediction.
* Input words are 7 DISTINCT random lowercase letters (no word knowledge, no
  repeated letters, so every step is unambiguous).
* Every item is rejected if any two states in its chain (input, intermediates,
  answer) are identical, or if its answer equals an exemplar answer, or its
  input equals an exemplar input.
* Format has no quotes:  reverse(abcdefg) = gfedcba

EXEMPLARS (used by the harness for every tier; none has more than 2 steps)
    STRING_EXEMPLARS below. They are not stored in the task file: import
    STRING_EXEMPLARS where the prompt is built.

Usage:
    python benchmark_strings.py            # generate
    python benchmark_strings.py --check    # re-validate existing file
"""
import json, re, random, argparse, statistics
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
STR_PATH = DATA_DIR / "tasks_strings.json"
STR_SEED = 20273
WORD_LEN = 7
OPS = {
    "reverse":        lambda s: s[::-1],
    "rotl":           lambda s: s[1:] + s[0],
    "upper":          lambda s: s.upper(),
    "swap_ends":      lambda s: s[-1] + s[1:-1] + s[0],
    "swap_first_two": lambda s: s[1] + s[0] + s[2:],
}
OP_NAMES = list(OPS)
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def render(word, ops):
    e = word
    for op in ops:
        e = f"{op}({e})"
    return e


def run(word, ops):
    states = [word]
    for op in ops:
        states.append(OPS[op](states[-1]))
    return states


# Fixed exemplars: (ops, word). Answers are computed, not typed.
_EX_SPEC = [(["reverse"], "qvbndzk"), (["upper"], "mfjxcpa"),
            (["rotl", "swap_ends"], "hgtyuwe")]
STRING_EXEMPLARS = [(render(w, o), run(w, o)[-1]) for o, w in _EX_SPEC]
EX_WORDS = {w for _, w in _EX_SPEC}
EX_ANSWERS = {a for _, a in STRING_EXEMPLARS}


def make_item(iid, tier, axis, word, ops):
    st = run(word, ops)
    return {
        "id": iid, "tier": tier, "axis": axis,
        "expression": render(word, ops), "answer": st[-1],
        "answer_type": "string", "input": word,
        "num_steps": len(ops), "depth": len(ops), "operations": list(ops),
        "steps": [[render(st[i], [op]), st[i + 1]] for i, op in enumerate(ops)],
        "intermediates": st[1:-1], "held_out": False,
    }


def sample(rng, ops_fn, n, tier, axis):
    items, seen, tries = [], set(), 0
    while len(items) < n:
        tries += 1
        if tries > 100000:
            raise RuntimeError(f"{tier}: cannot generate {n} unique items")
        word = "".join(rng.sample(LETTERS, WORD_LEN))
        ops = ops_fn()
        st = run(word, ops)
        if len(set(st)) != len(st):                 # a step changed nothing / cycled
            continue
        if word in EX_WORDS or st[-1] in EX_ANSWERS:
            continue
        e = render(word, ops)
        if e in seen:
            continue
        seen.add(e)
        items.append(make_item(f"{tier}_{len(items):02d}", tier, axis, word, ops))
    return items


def build(per_tier):
    rng = random.Random(STR_SEED)
    tasks = []
    for k in (2, 3, 4, 5):
        tasks += sample(rng, lambda k=k: rng.sample(OP_NAMES, k), per_tier,
                        f"str_{k}", "string_chain")
    for op in OP_NAMES:
        tasks += sample(rng, lambda op=op: [op], per_tier,
                        f"str_single_{op}", "single_step_matched")
    return tasks


_TOK = re.compile(r"(\w+)\(")


def parse_eval(expr):
    """Independent evaluator for the nested form (does not reuse render/run)."""
    ops = _TOK.findall(expr)
    word = expr[expr.rfind("(") + 1: expr.find(")")]
    val = word
    for op in reversed(ops):
        val = OPS[op](val)
    return ops[::-1], word, val


def validate(tasks):
    errs, ids = [], set()
    for t in tasks:
        i = t["id"]
        if i in ids:
            errs.append(f"{i}: duplicate id")
        ids.add(i)
        ops, word, val = parse_eval(t["expression"])
        if val != t["answer"]:
            errs.append(f"{i}: answer {t['answer']} != recomputed {val}")
        if ops != t["operations"] or word != t["input"]:
            errs.append(f"{i}: operations/input mismatch")
        if t["answer"] in EX_ANSWERS or word in EX_WORDS:
            errs.append(f"{i}: collides with an exemplar")
        st = run(word, ops)
        if len(set(st)) != len(st):
            errs.append(f"{i}: repeated state in chain")
        if st[1:-1] != t["intermediates"]:
            errs.append(f"{i}: intermediates mismatch")
        if len(t["steps"]) != t["num_steps"] or t["depth"] != len(ops):
            errs.append(f"{i}: step/depth count wrong")
        if len(word) != WORD_LEN or len(set(word)) != WORD_LEN:
            errs.append(f"{i}: bad input word")
        if "single" not in t["tier"] and len(set(ops)) != len(ops):
            errs.append(f"{i}: repeated op in chain")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--per_tier", type=int, default=50)
    a = ap.parse_args()
    if a.check:
        tasks = json.loads(STR_PATH.read_text())
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        tasks = build(a.per_tier)
    errs = validate(tasks)
    if errs:
        print(f"VALIDATION FAILED: {len(errs)} problem(s)")
        for e in errs[:20]:
            print("  ", e)
        raise SystemExit(1)
    if not a.check:
        STR_PATH.write_text(json.dumps(tasks, indent=2))
        print(f"Wrote {STR_PATH}")
    tiers = {}
    for t in tasks:
        tiers.setdefault(t["tier"], []).append(t)
    print(f"{len(tasks)} items validated")
    for k, v in tiers.items():
        print(f"  {k:<22} n={len(v)}")
    print("Exemplars:")
    for e, ans in STRING_EXEMPLARS:
        print(f"  {e} = {ans}")


if __name__ == "__main__":
    main()
