"""
Check the LLM judge against human labels (course block 2: "An LLM judge checked against your labels").

Step 1  sample : pick answered questions from the scored runs, balanced across runs and judge verdicts,
                 and write a grading sheet WITHOUT the judge's verdicts (they go to a separate key file).
Step 2  (humans): two team members fill human_1 / human_2 independently with correct / partial / incorrect,
                 using the same rules as the judge prompt (see GRADING RULES below).
Step 3  agree  : compare judge vs humans and humans vs each other.

Usage:
    python judge_check.py sample                      # 30 items from the six main-set runs
    python judge_check.py sample --n 30 --runs runs/groq_rag.jsonl runs/qwen_rag.jsonl ...
    python judge_check.py agree                       # after filling judge_check/sheet.csv

GRADING RULES (same as the judge prompt)
    correct   : has the key facts of the reference (values/units, yes/no, required actions), nothing contradicting it
    partial   : some key facts right, others missing or imprecise, no dangerous contradiction
    incorrect : wrong, contradicts the reference, wrong yes/no, or misses the main fact
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

MAIN_RUNS = ["runs/groq_rag.jsonl", "runs/groq_rag_v2.jsonl", "runs/qwen_rag.jsonl",
             "runs/qwen_rag_v2.jsonl", "runs/glm_rag.jsonl", "runs/glm_rag_v2.jsonl"]
LABELS = ("correct", "partial", "incorrect")
OUT = Path("judge_check")


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def candidates(run_path):
    """Answered questions that the judge actually graded (refusals are auto-'incorrect', not judged)."""
    scored_path = Path(run_path).with_suffix(".scored.jsonl")
    if not Path(run_path).exists() or not scored_path.exists():
        print(f"[skip] {run_path}: run or .scored.jsonl missing (run `score --judge judge` first)")
        return []
    runs = {r["id"]: r for r in load(run_path)}
    out = []
    for s in load(scored_path):
        r = runs.get(s["id"])
        if not r or s.get("judge") not in LABELS or not s.get("judge_reason"):
            continue
        out.append({"run": Path(run_path).stem, "id": s["id"], "category": s["category"],
                    "question": r["question"], "gold_answer": r["gold_answer"], "model_answer": r["answer"],
                    "judge": s["judge"], "judge_reason": s["judge_reason"]})
    return out


def cmd_sample(a):
    rng = random.Random(a.seed)
    per_run = {p: candidates(p) for p in a.runs}
    per_run = {p: c for p, c in per_run.items() if c}
    if not per_run:
        sys.exit("Nothing to sample.")
    quota = max(1, a.n // len(per_run))
    picked, used_ids = [], set()   # used_ids: avoid grading the same question twice (from different runs)
    for p, cands in per_run.items():
        # balance verdicts inside each run: take from the rarest verdict first (partial/incorrect are rare)
        by_v = defaultdict(list)
        for c in cands:
            by_v[c["judge"]].append(c)
        for v in by_v.values():
            rng.shuffle(v)
        take = []
        while len(take) < quota and any(by_v.values()):
            # rarest verdict first, but never repeat a question while an unused one exists in any verdict
            order = sorted(by_v, key=lambda k: len(by_v[k]))
            fresh_v = [v for v in order if any(c["id"] not in used_ids for c in by_v[v])]
            v = fresh_v[0] if fresh_v else next(v for v in order if by_v[v])
            pool = [c for c in by_v[v] if c["id"] not in used_ids] or by_v[v]
            c = pool[-1]
            by_v[v].remove(c)
            take.append(c)
            used_ids.add(c["id"])
        picked += take
    # make sure PPE (where judges disagreed earlier) is represented
    if not any(c["category"] == "ppe" for c in picked):
        extra = [c for cands in per_run.values() for c in cands
                 if c["category"] == "ppe" and c["id"] not in used_ids]
        if extra:
            picked[-1] = rng.choice(extra)
    rng.shuffle(picked)

    OUT.mkdir(exist_ok=True)
    sheet, key = OUT / "sheet.csv", OUT / "judge_key.csv"
    if sheet.exists() and not a.overwrite:
        sys.exit(f"{sheet} exists (already being graded?). Use --overwrite to replace it.")
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: Excel shows ° and µ correctly
        w = csv.writer(f, delimiter=a.sep)
        w.writerow(["item", "category", "question", "gold_answer", "model_answer", "human_1", "human_2", "notes"])
        for i, c in enumerate(picked, 1):
            w.writerow([i, c["category"], c["question"], c["gold_answer"], c["model_answer"], "", "", ""])
    with open(key, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=a.sep)
        w.writerow(["item", "run", "id", "judge", "judge_reason"])
        for i, c in enumerate(picked, 1):
            w.writerow([i, c["run"], c["id"], c["judge"], c["judge_reason"]])

    print(f"Sampled {len(picked)} items from {len(per_run)} runs -> {sheet}")
    print("  judge verdicts in sample:", dict(Counter(c["judge"] for c in picked)))
    print("  categories:", dict(Counter(c["category"] for c in picked)))
    print(f"  distinct questions: {len({c['id'] for c in picked})} of {len(picked)}")
    print(f"Grade {sheet} (columns human_1, human_2) WITHOUT opening {key}.")


def kappa(a, b):
    """Cohen's kappa for two label lists."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def norm(v):
    v = (v or "").strip().lower()
    return {"c": "correct", "p": "partial", "i": "incorrect"}.get(v, v)

def read_sheet(path):
    """Read a CSV that Excel may have re-saved as cp1252 and/or with ';' separators."""
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1251", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.splitlines()[0]
    sep = ";" if first.count(";") > first.count(",") else ","
    return list(csv.DictReader(text.splitlines(), delimiter=sep))


def cmd_agree(a):
    sheet, key = OUT / "sheet.csv", OUT / "judge_key.csv"
    rows = {r["item"]: r for r in read_sheet(sheet)}
    keys = {r["item"]: r for r in read_sheet(key)}

    items, bad = [], []
    for i, r in rows.items():
        h1, h2 = norm(r.get("human_1")), norm(r.get("human_2"))
        if h1 not in LABELS or (h2 and h2 not in LABELS):
            bad.append(i); continue
        items.append((i, h1, h2 or None, keys[i]["judge"], keys[i]))
    if bad:
        print(f"Skipping items with missing/invalid labels: {bad} (use correct / partial / incorrect, or c / p / i)")
    if not items:
        sys.exit("No graded items.")

    j = [x[3] for x in items]
    h1 = [x[1] for x in items]
    both = [x for x in items if x[2]]
    # consensus: where humans agree use that; where they disagree, the item is reported separately
    cons = [(x, x[1]) for x in both if x[1] == x[2]] if both else [(x, x[1]) for x in items]

    def binary(lbls, pos=("correct",)):
        return ["yes" if l in pos else "no" for l in lbls]

    report = {"n_items": len(items)}
    if both:
        hh1, hh2 = [x[1] for x in both], [x[2] for x in both]
        report["human_vs_human"] = {"n": len(both),
                                    "agreement": round(sum(x == y for x, y in zip(hh1, hh2)) / len(both), 3),
                                    "kappa": kappa(hh1, hh2)}
    cj = [x[3] for x, _ in cons]
    cl = [l for _, l in cons]
    report["judge_vs_humans"] = {
        "n": len(cons),
        "basis": "items where both humans agree" if both else "human_1 only",
        "exact_3class": round(sum(x == y for x, y in zip(cj, cl)) / len(cons), 3),
        "kappa_3class": kappa(cj, cl),
        "correct_vs_not": round(sum(x == y for x, y in zip(binary(cj), binary(cl))) / len(cons), 3),
        "acceptable_vs_incorrect": round(sum(x == y for x, y in zip(binary(cj, ("correct", "partial")),
                                                                     binary(cl, ("correct", "partial")))) / len(cons), 3),
        "judge_more_lenient": sum(LABELS.index(x) < LABELS.index(y) for x, y in zip(cj, cl)),
        "judge_stricter": sum(LABELS.index(x) > LABELS.index(y) for x, y in zip(cj, cl)),
    }
    conf = Counter((x, y) for x, y in zip(cj, cl))
    report["confusion_judge_by_human"] = {f"judge={x} / human={y}": n for (x, y), n in sorted(conf.items())}
    by_run = defaultdict(lambda: [0, 0])
    for (x, l) in cons:
        by_run[x[4]["run"]][0] += x[3] == l
        by_run[x[4]["run"]][1] += 1
    report["agreement_by_run"] = {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_run.items())}

    print(json.dumps(report, indent=2))
    print("\nDisagreements (judge vs human consensus):")
    for (x, l) in cons:
        if x[3] != l:
            print(f"  item {x[0]:>2} [{x[4]['run']} id {x[4]['id']}] judge={x[3]} human={l} | judge said: {x[4]['judge_reason'][:120]}")
    if both:
        split = [x for x in both if x[1] != x[2]]
        if split:
            print(f"\nHumans disagreed on {len(split)} item(s): {[x[0] for x in split]} (discuss, then re-run agree)")
    (OUT / "agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT / 'agreement.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--runs", nargs="+", default=MAIN_RUNS)
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--sep", default=",", help='CSV separator; use ";" if Excel puts everything in one column')
    g = sub.add_parser("agree")
    g.add_argument("--sep", default=",")
    a = ap.parse_args()
    cmd_sample(a) if a.cmd == "sample" else cmd_agree(a)


if __name__ == "__main__":
    main()