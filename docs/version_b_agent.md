# Version B: tool-using agent (block 5)

## Why tools
Error analysis of baseline and Version A (prompt v2) showed that 71–93% of failures are retrieval
failures: the gold SDS section never reaches the model. Two causes:

1. **Section misses (about 12 per run).** Even when BM25 is restricted to the correct SDS, it puts the gold
   section in the top 3 for only 24/53 answerable questions (main + held-out): Sections 14/15
   (transport, regulatory lists) repeat chemical names and win. Searching inside the **correct
   section** returns the gold page for 53/53 (`sections with >3 chunks: 0`). Picking the
   section is the whole problem, and it is a reading-comprehension decision → give it to the LLM.
2. **Name misses (1 per run).** "bleach" never matches "sodium hypochlorite" lexically.

## Tools and contracts (`sds_tools.py`, `TOOL_SPECS`)
| tool | kind | input | output |
|---|---|---|---|
| `resolve_chemical(name)` | structured-data query over `data/sources.csv` + synonyms printed in each SDS Section 1 + 4 common names | one chemical name, synonym or CAS | `{ok, query, matches:[{doc, name, cas, hazard_profile, matched_alias, match: exact/contains/fuzzy}], note}`; empty `matches` = not in the collection |
| `search_sds(doc, query, section?, k=3)` | BM25 (corpus IDF) restricted to one SDS and optionally one of the 16 standard sections | `doc` from resolve_chemical, query, section 1–16, k 1–5 | `{ok, doc, section, results:[{id, section, section_title, page, score, text}], note}` |

Arguments are validated against the JSON schema before the tool runs; a bad call returns
`{"ok": false, "error": ...}` to the model instead of crashing. Synonyms come from the documents,
not from our test questions; the manual list is `bleach`, `household bleach`, `ammonia`, `rubbing alcohol`.

## Loop (`agent.py`)
- Two ways to send the same tool calls, one loop: Qwen and GLM write `{"tool":..., "args":...}` /
  `{"final": {...}}` as JSON text (their vLLM / NVIDIA endpoints are not guaranteed to have native tool
  calling enabled). gpt-oss on Groq is trained to call tools natively and Groq rejects such calls
  unless the request has a `tools` parameter (HTTP 400 `tool_use_failed`), so for Groq the same
  `TOOL_SPECS` are sent as native `tools` and each native call is converted to the same action.
  Validation, budget, tracing and final-answer checks are identical; `tool_transport` in each record
  says which way the calls were sent. A call the API rejects is returned to the model as a format error.
- Native transport also declares a `final` tool (schema = the answer contract). Without it, gpt-oss tried
  to send its refusal to a made-up tool `json`, Groq rejected it 3 times and the agent stopped
  (2/50 questions, ids 43 and 48, first run kept in `runs/archive/`). If the API still rejects a call,
  the text the model generated (`failed_generation`) is read by the same JSON parser before giving up.
- Only the first JSON object of a reply is executed and stored in the history, so a model cannot
  write fabricated tool results.
- Budget: 6 tool calls, 9 model calls; 3 format errors → stop and refuse.
- Final answer is schema-checked; citations must be chunk ids returned by `search_sds`.
- Every step is traced in the run record (`steps`: latency, tokens, tool, args, returned ids).

## Autonomy level and why no approval step
The agent chooses which chemicals to look up, which sections to read and when to stop. All tools are
read-only over local files, there are no external effects, and the step budget bounds cost, so
no action needs human approval. The assistant's output is advice to a human, who makes the
decision. If a consequential tool is added later (e.g. logging an incident or ordering a chemical), it must
go through an approval step.

## Prompt
`prompts/agent_v1.txt` keeps the v2 answer rules (2–8) so that A → B measures the effect of the tools,
not of new rules. Changes: retrieval workflow, SDS section map, rule 5 no longer lists common names
(resolve_chemical does that).

## How to run
```
python run_eval.py generate --provider glm --mode agent                    # runs/glm_agent.jsonl
python run_eval.py suite --providers glm --judge judge                     # baseline + A + B, scored
python run_eval.py suite --providers glm --golden golden/heldout.jsonl --judge judge
python tests/test_agent.py                                                 # offline tests, no API
```
Metrics added for every mode: `schema_valid` (block 1), `retrieved_chunks_mean`; for the agent also
`tool_calls_mean`, `llm_calls_mean`. For the agent, `retrieval_hit_*` = the gold section was among the
chunks the agent read (not top-5), and MRR is by reading order, so MRR is not comparable with the RAG runs.
