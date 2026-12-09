"""Quick look at an agent run file: one line per question, exit code 1 if any question failed.

  python check_agent_run.py runs/glm_agent.jsonl
"""
import json
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/glm_agent.jsonl")
if not path.exists():
    sys.exit(f"{path} does not exist: generation saved nothing (see the error above it)")

rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
bad = 0
for r in rows:
    if r.get("error"):
        bad += 1
        print(f"id {r['id']:>2}  ERROR  {r['error'][:150]}")
        continue
    calls = [f"{s['tool']}({', '.join(f'{k}={v}' for k, v in s.get('args', {}).items())})"
             for s in r.get("steps", []) if s.get("action") == "tool"]
    ok = r.get("stop_reason") == "final"
    bad += not ok
    print(f"id {r['id']:>2}  {r.get('stop_reason'):13} schema_ok={r.get('schema_ok')}  {r.get('latency_s', 0):5.1f}s  "
          f"{'REFUSED' if r.get('refused') else 'answer'}: {(r.get('answer') or '')[:70]}")
    for c in calls:
        print(f"         -> {c[:120]}")
    for p in r.get("schema_problems") or []:
        print(f"         !! {p}")
print(f"\n{len(rows)} records, {bad} not finished properly")
sys.exit(1 if bad or not rows else 0)
