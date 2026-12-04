"""Quick health check of every run file: questions, errors, prompt, thinking, stale chunk ids.

Usage:  python audit_runs.py            (looks at runs/*.jsonl)
"""
import glob
import json
import statistics
from pathlib import Path

STALE = ("hydrochloric-acid_fisher", "potassium_permanganate__")   # chunk ids from before the re-chunk

print(f"{'file':28} {'n':>3} {'err':>4} {'model':22} {'prompt':12} {'think':8} {'compl_tok':>9}  stale_ids")
for path in sorted(glob.glob("runs/*.jsonl")):
    if path.endswith(".scored.jsonl"):
        continue
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        print(f"{Path(path).stem:28} empty"); continue
    errs = sum(1 for r in rows if r.get("error"))
    ct = [r["usage"].get("completion_tokens") for r in rows if r.get("usage") and r["usage"].get("completion_tokens")]
    stale = any(any(s in x["id"] for s in STALE) for r in rows for x in r.get("retrieved", []))
    m = rows[0]
    print(f"{Path(path).stem:28} {len(rows):>3} {errs:>4} {str(m.get('model'))[:22]:22} "
          f"{str(m.get('prompt_version')):12} {str(m.get('thinking', '?')):8} "
          f"{(round(statistics.mean(ct)) if ct else '-'):>9}  {'YES - re-run' if stale else 'ok'}")