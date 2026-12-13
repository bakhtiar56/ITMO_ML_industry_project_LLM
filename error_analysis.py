"""Error analysis over scored runs (block 2).

Every failure gets exactly one class, from the retrieval flags, the refusal flag and the judge verdict:

  retrieval_miss_doc      answerable, the right SDS is not in the top-k at all (e.g. "bleach" vs sodium hypochlorite)
  retrieval_miss_section  right SDS retrieved, but not the gold section; model refused / said "not in excerpts"
  retrieval_miss_wrong    gold section not retrieved; model answered from another section (e.g. Section 14 transport
                          class given for a Section 2 hazard question)
  false_refusal           gold section WAS retrieved, but the model refused / said "not specified"
  incomplete              gold section retrieved, answer judged partial
  wrong_answer            gold section retrieved, model answered, judge says incorrect
  answered_unanswerable   should have refused, gave an answer

"Non-answers" ("the excerpts do not state ...") count as refusals: functionally the user gets no answer.
Severity: refusals and non-answers are SAFE failures; wrong/partial content needs human review
(see the `review` column and the hand notes in REVIEW_NOTES).

Usage:
  python error_analysis.py                                 # 6 main runs
  python error_analysis.py --runs runs/groq_rag.jsonl runs/groq_rag_v2.jsonl
  python error_analysis.py --golden golden/heldout.jsonl --runs "runs/*_heldout.jsonl" --out runs/error_analysis_heldout
"""
import argparse
import csv
import glob
import json
import re
from collections import Counter, OrderedDict
from pathlib import Path

MAIN_RUNS = ["groq_rag", "groq_rag_v2", "qwen_rag", "qwen_rag_v2", "glm_rag", "glm_rag_v2"]
CLASSES = ["retrieval_miss_doc", "retrieval_miss_section", "retrieval_miss_wrong",
           "false_refusal", "incomplete", "wrong_answer", "answered_unanswerable"]

NON_ANSWER = re.compile(
    r"(do(es)?\s+not\s+(state|contain|include|specify|provide|list|mention|describe|give)"
    r"|not\s+(provided|specified|mentioned|included|listed|stated)"
    r"|no\s+(information|data|specific)|cannot\s+be\s+determined)", re.I)

# Hand review of answered failures (team to confirm). key: (run, id) or ("*", id) for all runs.
REVIEW_NOTES = {
    ("*", 23): "sodium azide + HCl: SDS says azide is incompatible with acids; any non-'No' answer is a missed hazard",
    ("groq_rag_v2", 23): "DANGEROUS-LEANING: says azide 'is not mentioned' among HCl incompatibilities, implying it is fine",
    ("*", 33): "chloroform inhalation: 'if breathing is difficult' replaces 'if not breathing' as trigger for artificial respiration",
    ("*", 40): "gives Section 14 transport class 6.1 instead of Section 2 GHS hazard classes (retrieval of wrong section)",
    ("*", 47): "borderline gold: SDS has a spill procedure; answer says follow SDS rather than approving warehouse method (safe)",
    ("*", 6): "hexane solubility: SDS says 'Immiscible'; BM25 misses because question says 'soluble'",
    ("*", 22): "'bleach' never matches 'sodium hypochlorite' in BM25 -> synonym resolution needed (Version B)",
}


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def expand(patterns):
    out = []
    for p in patterns:
        ms = sorted(glob.glob(p)) or [p]
        for m in ms:
            if m.endswith(".scored.jsonl"):
                m = m.replace(".scored.jsonl", ".jsonl")
            if m not in out and Path(m).exists():
                out.append(m)
    return out


def classify(s, r):
    if not s["answerable"]:
        return None if s.get("refused") else "answered_unanswerable"
    if s.get("judge") == "correct":
        return None
    non_answer = s.get("refused") or (s.get("judge") == "incorrect" and bool(NON_ANSWER.search(r.get("answer") or "")))
    if not s.get("hit_section"):
        if not s.get("hit_doc"):
            return "retrieval_miss_doc"
        return "retrieval_miss_section" if non_answer else "retrieval_miss_wrong"
    if non_answer:
        return "false_refusal"
    return "incomplete" if s.get("judge") == "partial" else "wrong_answer"


def note_for(run, qid):
    return REVIEW_NOTES.get((run, qid)) or REVIEW_NOTES.get(("*", qid), "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[f"runs/{n}.jsonl" for n in MAIN_RUNS])
    ap.add_argument("--golden", default="golden/fixed.jsonl")
    ap.add_argument("--out", default="runs/error_analysis", help="writes <out>.csv and <out>.md")
    a = ap.parse_args()

    gold = {g["id"]: g for g in load_jsonl(a.golden)}
    rows, counts, totals = [], OrderedDict(), {}
    for path in expand(a.runs):
        run = Path(path).stem
        scored_p = Path(path).with_suffix(".scored.jsonl")
        if not scored_p.exists():
            print(f"skip {run}: no .scored.jsonl (run `run_eval.py score` first)")
            continue
        raw = {r["id"]: r for r in load_jsonl(path)}
        scored = [s for s in load_jsonl(scored_p) if s["id"] in gold]
        if any(s["answerable"] and s.get("judge") is None and not s.get("refused") for s in scored):
            print(f"warning {run}: some answers have no judge verdict (score with --judge judge)")
        c = Counter()
        for s in scored:
            r = raw[s["id"]]
            cls = classify(s, r)
            if not cls:
                continue
            c[cls] += 1
            rows.append({
                "run": run, "id": s["id"], "category": s["category"], "class": cls,
                "safe": "yes" if cls in ("retrieval_miss_doc", "retrieval_miss_section", "false_refusal")
                        and (s.get("refused") or NON_ANSWER.search(r.get("answer") or "")) else "review",
                "hit_doc": s.get("hit_doc"), "hit_section": s.get("hit_section"), "refused": s.get("refused"),
                "judge": s.get("judge"), "question": gold[s["id"]]["question"],
                "answer": (r.get("answer") or "").replace("\n", " ")[:400],
                "judge_reason": s.get("judge_reason") or "", "note": note_for(run, s["id"]),
            })
        counts[run] = c
        totals[run] = (sum(1 for s in scored if s["answerable"]), sum(1 for s in scored if not s["answerable"]))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["run"])
        w.writeheader()
        w.writerows(rows)

    # summary table
    runs = list(counts)
    lines = ["# Error analysis", "", f"Golden set: `{a.golden}`. One class per failure; see error_analysis.py for definitions.", "",
             "| class | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
    for cls in CLASSES:
        lines.append(f"| {cls} | " + " | ".join(str(counts[r][cls]) for r in runs) + " |")
    lines.append("| **failures / answerable+unanswerable** | " + " | ".join(
        f"**{sum(counts[r].values())}** / {totals[r][0]}+{totals[r][1]}" for r in runs) + " |")
    retr = {r: counts[r]["retrieval_miss_doc"] + counts[r]["retrieval_miss_section"] + counts[r]["retrieval_miss_wrong"] for r in runs}
    lines.append("| share caused by retrieval | " + " | ".join(
        f"{retr[r] / max(1, sum(counts[r].values())):.0%}" for r in runs) + " |")

    # questions that fail in every run (systematic) vs fixed by v2
    fail = {r: {x["id"] for x in rows if x["run"] == r} for r in runs}
    if runs:
        always = set.intersection(*fail.values())
        lines += ["", f"**Fail in every run ({len(always)}):** " + ", ".join(
            f"{i} ({gold[i]['category']})" for i in sorted(always))]
    pairs = [(b, b + "_v2") for b in runs if b + "_v2" in runs]
    for b, v in pairs:
        fixed, broke = sorted(fail[b] - fail[v]), sorted(fail[v] - fail[b])
        lines.append(f"- {b} -> {v}: fixed {fixed}, newly failing {broke}")

    lines += ["", "## Examples (one per class, first run where it occurs)", ""]
    for cls in CLASSES:
        ex = next((x for x in rows if x["class"] == cls), None)
        if ex:
            lines.append(f"- **{cls}** — {ex['run']} id {ex['id']}: *{ex['question']}* → \"{ex['answer'][:160]}\""
                         + (f" — {ex['note']}" if ex["note"] else ""))
    reviewed = [x for x in rows if x["note"] and (x["safe"] == "review" or (x["run"], x["id"]) in REVIEW_NOTES)]
    if reviewed:
        lines += ["", "## Answered failures with review notes", ""]
        for x in reviewed:
            lines.append(f"- {x['run']} id {x['id']} [{x['class']}, judge={x['judge']}]: {x['note']}")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:len(CLASSES) + 8 + len(pairs) + 2]))
    print(f"\nWrote {out.with_suffix('.csv')} ({len(rows)} rows) and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
