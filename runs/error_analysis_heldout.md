# Error analysis

Golden set: `golden/heldout.jsonl`. One class per failure; see error_analysis.py for definitions.

| class | groq_rag_heldout | groq_rag_v2_heldout | groq_agent_heldout | qwen_rag_heldout | qwen_rag_v2_heldout | qwen_agent_heldout |
|---|---|---|---|---|---|---|
| retrieval_miss_doc | 1 | 1 | 0 | 1 | 1 | 0 |
| retrieval_miss_section | 3 | 1 | 0 | 3 | 3 | 0 |
| retrieval_miss_wrong | 1 | 3 | 1 | 1 | 1 | 0 |
| false_refusal | 0 | 0 | 0 | 0 | 0 | 1 |
| incomplete | 1 | 1 | 2 | 1 | 1 | 0 |
| wrong_answer | 0 | 0 | 1 | 0 | 0 | 0 |
| answered_unanswerable | 0 | 0 | 1 | 0 | 0 | 0 |
| **failures / answerable+unanswerable** | **6** / 12+3 | **6** / 12+3 | **5** / 12+3 | **6** / 12+3 | **6** / 12+3 | **1** / 12+3 |
| share caused by retrieval | 83% | 83% | 20% | 83% | 83% | 0% |

**Fail in every run (0):** 

## Examples (one per class, first run where it occurs)

- **retrieval_miss_doc** — groq_rag_heldout id 60: *Can acetonitrile share a cabinet with sodium hydroxide?* → "The provided SDS excerpts do not contain information about acetonitrile, so compatibility cannot be determined."
- **retrieval_miss_section** — groq_rag_heldout id 53: *Someone swallowed potassium hydroxide. Should we make them vomit?* → "The SDS does not provide guidance on whether to induce vomiting after ingestion of potassium hydroxide."
- **retrieval_miss_wrong** — groq_rag_heldout id 54: *Can I store potassium permanganate next to paper towels and other combustibles?* → "No. The SDS states that potassium permanganate should not be stored near combustible materials."
- **false_refusal** — qwen_agent_heldout id 56: *Which glove material should I use for toluene, nitrile or butyl?* → "The toluene SDS does not specify a glove material; it only says to 'wear appropriate protective gloves and clothing to prevent skin exposure,' so it does not st"
- **incomplete** — groq_rag_heldout id 62: *Can I keep 30% hydrogen peroxide in a metal container?* → "No. The SDS states that 30% hydrogen peroxide should not be stored in metal containers."
- **wrong_answer** — groq_agent_heldout id 57: *What's the OSHA PEL for acetone?* → "The OSHA PEL for acetone is listed as (Vacated)."
- **answered_unanswerable** — groq_agent_heldout id 64: *Should our lab switch from methanol to ethanol for cleaning glassware?* → "Yes. Both the methanol and ethanol SDS list only strong oxidizing agents, strong acids, acid anhydrides, acid chlorides, and (for methanol) strong bases and met"
