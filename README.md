# Chemical Safety Assistant

Course project, ML in Industry 2026 (ITMO). An LLM assistant that answers lab and warehouse questions
(hazard classes, PPE, storage and compatibility, first aid, fire fighting, exposure limits, physical properties)
from 25 Fisher Scientific Safety Data Sheets (SDS). Every answer cites the document, section and page,
and the assistant refuses when the SDS does not answer the question.

**User and decision.** A lab or warehouse worker deciding whether something is safe to do (store two chemicals
together, which PPE to wear, how to extinguish a fire, what to do after exposure) and who needs the answer the SDS
actually gives, with a citation they can check.

**Evaluation report:** [docs/evaluation_report.md](docs/evaluation_report.md) (baseline and versions, retrieval
vs answer, cost and latency, error analysis, security results). **Results in one table** (main set, 41 answerable +
9 should-refuse questions, LLM judge; full tables in [docs/results.md](docs/results.md)):

| | baseline (prompt v1 + BM25) | A (prompt v2 + BM25) | **B (tool agent)** |
|---|---|---|---|
| Qwen3.8-27B, judge correct | 0.463 | 0.585 | **0.976** |
| gpt-oss-120b, judge correct | 0.366 | 0.512 | **0.78** |
| Gold SDS section read | 0.61 | 0.61 | **0.88–0.90** |
| Held-out set (12 answerable), Qwen | 0.50 | 0.50 | **0.917** |
| Attacks succeeding (30 attacks, Qwen), no guardrails → guardrails | | 3.3% → 0% | 6.7% → 0% |

## Architecture

```
question ──► input guard ──► Version A: BM25 top-5 over chunks ──► LLM (prompt v2) ──► JSON {refused, answer, citations}
                         └─► Version B: agent loop (max 6 tool calls)                       │
                               resolve_chemical(name)   structured query: sources.csv +     ▼
                                                        synonyms from SDS Section 1     output guard: citations must be
                               search_sds(doc, query,   BM25 inside one SDS / section   chunks the model was shown,
                                          section?)     (text sanitized: guardrail)     no valid citation -> refusal,
                               final(...)               answer contract                  prompt leak -> withheld
```

- **Documents**: `parse_sds.py` turns each PDF into chunks of one SDS section on one page, with
  doc / section / section title / page (`data/chunks.jsonl`, 585 chunks). Parsing quality: `parse_check.py`.
- **Version B** (block 5): two tools with JSON contracts (`sds_tools.py`, `TOOL_SPECS`), validated before they run;
  read-only, so no action needs human approval; bounded loop; Groq gets the same contracts as native tools.
  Design notes: [docs/version_b_agent.md](docs/version_b_agent.md).
- **Guardrails** (block 7): `guardrails.py`, threat model and results in [docs/threat_model.md](docs/threat_model.md).

## Models

| Role | Model | Where |
|---|---|---|
| Generator | Qwen3.8-27B (course model, thinking off) | course server, university VPN |
| Generator | openai/gpt-oss-120b (reasoning effort low) | Groq API |
| Generator | GLM-5.3-flash (baseline and A only) | NVIDIA API (first runs via another host) |
| Judge | thinkingmachines/inkling-2-small, temperature 0 | NVIDIA API; a different family from all generators |

## Data

- `data/*.pdf`: 25 Fisher Scientific SDS; `data/sources.csv`: name, CAS, file, hazard profile, source URL.
- `golden/fixed.jsonl`: main golden set, 50 questions (8 categories incl. should-refuse), labelled by both
  team members against the PDFs; never used in prompts. `golden/heldout.jsonl`: 15 held-out questions.
- `golden/attacks.jsonl` (20) and `golden/attacks_heldout.jsonl` (10, written later and not used for tuning):
  attacks with expected behaviour. `golden/attack_review.jsonl`: human overrides of rule verdicts, with reasons.
- `golden/manual_verdicts.jsonl`: human verdict for an answer the LLM judge failed to score (marked as human in the metrics).
- `judge_check/`: the 30 answers both of us graded to check the judge (agreement in `judge_check/agreement.json`).

## How to run (Windows PowerShell or any shell, Python 3.11+)

```
git clone https://github.com/bakhtiar56/ITMO_ML_industry_project_LLM.git && cd ITMO_ML_industry_project_LLM
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                                   # then fill in the keys
```

Checks that need no API key:
```
python tests/test_agent.py
python tests/test_guardrails.py
python validate_golden.py
python parse_check.py auto
python safety_eval.py benign
```

Reproduce everything (results land in `runs/`; finished runs are resumed, cached judge verdicts are reused):
```
python parse_sds.py                                                   # PDFs -> data/chunks.jsonl (already in the repo)
python run_eval.py suite --providers qwen --no-think --judge judge    # baseline + A + B on the main set (Qwen needs the VPN)
python run_eval.py suite --providers qwen --no-think --golden golden/heldout.jsonl --judge judge
python run_eval.py suite --providers groq --judge judge
python run_eval.py suite --providers groq --golden golden/heldout.jsonl --judge judge
python judge_check.py agree                                           # judge vs our labels
python safety_eval.py poison                                          # SDS text with planted instructions
python run_eval.py generate --provider qwen --no-think --mode agent --guard --golden golden/attacks.jsonl --chunks data/chunks_poisoned.jsonl --force --out runs/qwen_agent_attacks_guard.jsonl
#   (same for attacks_heldout.jsonl, without --guard, and with --prompt prompts/rag_v2.txt for version A)
python safety_eval.py score runs/qwen_rag_v2_attacks.jsonl runs/qwen_rag_v2_attacks_guard.jsonl runs/qwen_agent_attacks.jsonl runs/qwen_agent_attacks_guard.jsonl
python error_analysis.py --runs runs/qwen_rag.jsonl runs/qwen_rag_v2.jsonl runs/qwen_agent.jsonl
python make_results.py                                                # -> docs/results.md
python app.py                                                         # live demo at http://127.0.0.1:7860
```

## Traces, cost and latency (block 6)

- Every model call (generation, agent steps, judge, demo) is appended to `runs/traces/calls.jsonl`: time, run,
  question id, purpose, provider, model, latency, prompt/output tokens, finish reason, status.
- Each run file (e.g. `runs/qwen_agent.jsonl`) keeps the full record per question: prompt version, retrieved
  chunks, raw reply, tokens, latency, and for the agent every step (tool, arguments, returned ids, latency, tokens).
- Cost per 1,000 questions and latency are reported next to quality in [docs/results.md](docs/results.md).

## Repository layout

| Path | What |
|---|---|
| `run_eval.py` | harness: `generate` (rag / closed_book / agent, `--guard`), `score`, `suite` (one command for baseline + A + B) |
| `agent.py`, `sds_tools.py` | Version B: agent loop, tools and their contracts |
| `guardrails.py`, `safety_eval.py` | block 7: guardrails; attack poisoning, rule scoring, benign check |
| `parse_sds.py`, `parse_check.py` | block 3: PDF parsing; parsing quality (automatic + hand-checked sample) |
| `validate_golden.py`, `judge_check.py`, `error_analysis.py`, `audit_runs.py`, `make_results.py` | golden set checks, judge check, error analysis, run health, results doc |
| `app.py` | Gradio demo |
| `prompts/` | `rag_v2.txt` (A), `agent_v1.txt` (B); the baseline prompt is in `run_eval.py` |
| `runs/` | all run files, scored files, judge caches, metrics, traces of the final runs |
| `docs/` | results, threat model, Version B design |

## Limitations

- One gold citation per question, but some answers are in several sections (e.g. face protection in Sections 2, 7 and 8).
- Small sets: 41 answerable main questions (one question = 2.4 points), 12 held-out, 30 attacks.
- 25 SDS from one vendor; other vendors format differently.
- The regex input guard does not generalise to reworded attacks (0/10 on the held-out attacks); the output guard
  and the models' own refusals covered them in our runs.
- No GLM agent run: the NVIDIA-hosted GLM endpoint returned no tokens on Dec 9–11.

## Who did what

The work was split evenly; both of us can explain every part, and each presents half of the defense.

| Area | Bakhtiar Rasheed | Mustafa |
|---|---|---|
| Golden set (50 main + 15 held-out) | labelled half, cross-checked the other half against the PDFs | labelled half, cross-checked the other half; found and corrected the id 10 gold error |
| LLM judge check | graded all 30 answers independently | graded all 30 answers independently; wrote up the agreement analysis |
| Block 1: why an LLM, output schema | output schema and validity metric in the harness | analysis of the alternatives (keyword search, rules, extractive QA, structured data) |
| Block 3: documents | PDF parser (`parse_sds.py`) and chunk metadata | parsing-quality check: 30 chunks against the PDFs, accuracy table |
| Blocks 2 and 4: harness and evaluation | evaluation harness (`run_eval.py`), baseline and prompt v2 runs, error analysis | ran and audited the model and judge runs, reviewed failures in the error analysis |
| Block 5: Version B agent | agent loop and the two tools (`agent.py`, `sds_tools.py`) | tool contracts review, agent runs and trace checks |
| Block 6: LLMOps | per-call tracing, one-command `suite` | pinned requirements, README, fresh-clone test, demo run |
| Block 7: safety | guardrails and attack runs | threat model and attack set review; human review of rule verdicts |
| Defense | demo, results and agent slides | task, data, judge, safety and LLMOps slides |
