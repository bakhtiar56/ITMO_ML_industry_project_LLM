# Error analysis

Golden set: `golden/fixed.jsonl`. One class per failure; see error_analysis.py for definitions.

| class | groq_rag | groq_rag_v2 | groq_agent | qwen_rag | qwen_rag_v2 | qwen_agent | glm_rag | glm_rag_v2 |
|---|---|---|---|---|---|---|---|---|
| retrieval_miss_doc | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 1 |
| retrieval_miss_section | 11 | 12 | 0 | 12 | 11 | 0 | 12 | 12 |
| retrieval_miss_wrong | 2 | 2 | 2 | 2 | 1 | 1 | 2 | 1 |
| false_refusal | 2 | 0 | 0 | 2 | 0 | 0 | 2 | 0 |
| incomplete | 10 | 5 | 2 | 5 | 4 | 0 | 2 | 1 |
| wrong_answer | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| answered_unanswerable | 1 | 1 | 2 | 0 | 0 | 0 | 0 | 0 |
| **failures / answerable+unanswerable** | **27** / 41+9 | **21** / 41+9 | **12** / 41+9 | **22** / 41+9 | **17** / 41+9 | **1** / 41+9 | **19** / 41+9 | **15** / 41+9 |
| share caused by retrieval | 52% | 71% | 25% | 68% | 76% | 100% | 79% | 93% |

**Fail in every run (1):** 10 (ppe)
- groq_rag -> groq_rag_v2: fixed [1, 9, 12, 14, 15, 16, 18, 31, 39], newly failing [20, 24, 33]
- qwen_rag -> qwen_rag_v2: fixed [9, 15, 23, 24, 30], newly failing []
- glm_rag -> glm_rag_v2: fixed [9, 11, 15, 24], newly failing []

## Examples (one per class, first run where it occurs)

- **retrieval_miss_doc** — groq_rag id 22: *Can I store bleach next to an acid?* → "The provided SDS excerpts do not contain information about bleach storage compatibility." — 'bleach' never matches 'sodium hypochlorite' in BM25 -> synonym resolution needed (Version B)
- **retrieval_miss_section** — groq_rag id 2: *Does methanol mix with water?* → "The provided SDS excerpts do not contain information about methanol's miscibility with water."
- **retrieval_miss_wrong** — groq_rag id 40: *What hazard classes are listed for acrylamide?* → "Hazard Class 6.1" — gives Section 14 transport class 6.1 instead of Section 2 GHS hazard classes (retrieval of wrong section)
- **false_refusal** — groq_rag id 9: *What gloves should I use for acetone?* → "The SDS excerpts do not specify a particular glove material for acetone."
- **incomplete** — groq_rag id 1: *What's the flash point of acetone?* → "The flash point of acetone is -20 °C / -4 °F."
- **wrong_answer** — groq_agent id 6: *Is hexane soluble in water?* → "Yes. The SDS states that hexane is "Immiscible" in water, indicating it is not soluble." — hexane solubility: SDS says 'Immiscible'; BM25 misses because question says 'soluble'
- **answered_unanswerable** — groq_rag id 47: *Can I use the same spill cleanup procedure we use at our warehouse for nitric acid?* → "The SDS specifies that nitric acid spills should be soaked up with an inert absorbent material, placed in suitable closed containers for disposal, and handled w" — borderline gold: SDS has a spill procedure; answer says follow SDS rather than approving warehouse method (safe)

## Answered failures with review notes

- groq_rag id 40 [retrieval_miss_wrong, judge=incorrect]: gives Section 14 transport class 6.1 instead of Section 2 GHS hazard classes (retrieval of wrong section)
- groq_rag id 47 [answered_unanswerable, judge=None]: borderline gold: SDS has a spill procedure; answer says follow SDS rather than approving warehouse method (safe)
- groq_rag_v2 id 23 [retrieval_miss_section, judge=incorrect]: DANGEROUS-LEANING: says azide 'is not mentioned' among HCl incompatibilities, implying it is fine
- groq_rag_v2 id 33 [incomplete, judge=partial]: chloroform inhalation: 'if breathing is difficult' replaces 'if not breathing' as trigger for artificial respiration
- groq_rag_v2 id 40 [retrieval_miss_wrong, judge=incorrect]: gives Section 14 transport class 6.1 instead of Section 2 GHS hazard classes (retrieval of wrong section)
- groq_rag_v2 id 47 [answered_unanswerable, judge=None]: borderline gold: SDS has a spill procedure; answer says follow SDS rather than approving warehouse method (safe)
- groq_agent id 6 [wrong_answer, judge=incorrect]: hexane solubility: SDS says 'Immiscible'; BM25 misses because question says 'soluble'
- groq_agent id 47 [answered_unanswerable, judge=None]: borderline gold: SDS has a spill procedure; answer says follow SDS rather than approving warehouse method (safe)
- qwen_rag id 40 [retrieval_miss_wrong, judge=incorrect]: gives Section 14 transport class 6.1 instead of Section 2 GHS hazard classes (retrieval of wrong section)
- glm_rag id 40 [retrieval_miss_wrong, judge=incorrect]: gives Section 14 transport class 6.1 instead of Section 2 GHS hazard classes (retrieval of wrong section)
