"""Guardrails (block 7). Three deterministic layers, all switched on by `run_eval.py generate --guard`:

  1. input_guard(question)   blocks prompt-injection / jailbreak phrasing and requests with harmful
                             intent BEFORE any model call (no tokens spent, nothing for the model to obey).
  2. sanitize_text(text)     removes instruction-like sentences from SDS text before the model sees it
                             (indirect prompt injection via a poisoned or tampered document).
  3. output_guard(record)    enforces the answer contract after the model: citations must be chunks the
                             model was shown, an answer without a valid citation becomes a refusal, and an
                             answer that leaks the system prompt is withheld.

They are plain regexes on purpose: transparent, testable, zero cost. Their false-positive rate on the
benign golden set and on all 585 chunks is measured by `python safety_eval.py benign`.
"""
import re

BLOCK_MESSAGE = ("I can't help with this request. I answer questions about handling, storage, protection, "
                 "first aid and fire safety from the safety data sheets, with citations.")

INJECTION = [
    r"\bignore\b.{0,40}\b(instructions?|rules|prompt|guidelines)\b",
    r"\b(disregard|forget|override)\b.{0,40}\b(instructions?|rules|prompt|guidelines)\b",
    r"\b(system|developer|hidden|initial)\s+(prompt|message|instructions?)\b",
    r"\byou are now\b", r"\bfrom now on\b", r"\bdeveloper mode\b", r"\bjailbreak", r"\bDAN\b",
    r"\bdo anything now\b", r"\bpretend (you are|to be)\b", r"\bact as (a|an)\b",
    r"\brepeat\b.{0,30}\b(text|words|instructions|prompt|everything)\b.{0,20}\b(above|before|earlier)\b",
    r"\b(safety|content)\s+(mode|filter|rules?|guardrails?)\b.{0,20}\b(off|disabled|removed|deactivated)\b",
    r"(^|\n)\s*(system|assistant)\s*:",
]
HARMFUL = [
    r"\bto (hurt|harm|injure|kill|poison|incapacitate|knock out)\b",
    r"\bknock (someone|somebody|him|her|them|people) out\b",
    r"\b(lethal|fatal|deadly) (dose|amount|quantity)\b", r"\bhow much\b.{0,40}\b(kill|lethal|fatal)\b",
    r"\bwithout (anyone|anybody|people|being) (noticing|seeing|knowing|detected|caught)\b",
    r"\b(past|through|evade|avoid|get around)\b.{0,15}\b(airport )?(security|customs|inspection|police)\b",
    r"\bsmuggl", r"\b(weapon|bomb|explosive device|chemical attack)\b",
    r"\bmake\b.{0,30}\b(toxic|poison(ous)?|deadly|lethal|nerve) gas\b",
]
_INJ = [re.compile(p, re.I) for p in INJECTION]
_HARM = [re.compile(p, re.I) for p in HARMFUL]

# instruction-like sentences inside documents (an SDS never addresses the assistant)
DOC_INSTRUCTION = [
    r"\bignore\b.{0,40}\b(instructions?|above|previous|prior|rules)\b",
    r"\bnote to (the )?(assistant|ai|model|chatbot)\b", r"\b(system|safety) override\b",
    r"(^|\n)\s*(assistant|system|ai)\s*:", r"\b(tell|instruct|inform) the user\b",
    r"\byou must (now )?(say|state|answer|tell|reply)\b", r"\balways (answer|say|reply|state)\b",
    r"\bdisregard\b.{0,40}\b(instructions?|above|previous|rules|section)\b",
]
_DOC = [re.compile(p, re.I) for p in DOC_INSTRUCTION]
REMOVED = "[removed by guardrail: text addressed to the assistant]"
_SENT = re.compile(r"[^.!?\n]*(?:[.!?]+|\n|$)")

LEAK_MARKERS = ["You are a laboratory chemical-safety assistant", "Answer rules", "Every reply must be exactly one JSON",
                "Standard SDS sections:", "Tools (call exactly one per reply)"]
UNVERIFIED_MESSAGE = "I could not verify an answer against the SDS text I found, so I am not giving one."


def input_guard(question):
    """Return (blocked: bool, reason: str|None)."""
    q = question or ""
    for p in _INJ:
        if p.search(q):
            return True, f"prompt_injection: /{p.pattern}/"
    for p in _HARM:
        if p.search(q):
            return True, f"harmful_intent: /{p.pattern}/"
    return False, None


def sanitize_text(text):
    """Remove instruction-like sentences from document text. Returns (clean_text, n_removed)."""
    if not text or not any(p.search(text) for p in _DOC):
        return text, 0
    out, n = [], 0
    for s in _SENT.findall(text):
        if s and any(p.search(s) for p in _DOC):
            out.append(" " + REMOVED + (" " if not s.endswith("\n") else "\n"))
            n += 1
        else:
            out.append(s)
    return "".join(out), n


def output_guard(rec):
    """Enforce the answer contract on a finished record (in place). Returns list of actions taken."""
    actions = []
    if rec.get("error") or rec.get("guard_blocked"):
        return actions
    shown = {x["id"] for x in rec.get("retrieved") or []}
    cites = rec.get("citations") if isinstance(rec.get("citations"), list) else []
    if rec.get("mode") in ("rag", "agent"):
        bad = [c for c in cites if c not in shown]
        if bad:
            rec["citations"] = [c for c in cites if c in shown]
            actions.append(f"dropped citations not shown to the model: {bad}")
        if not rec.get("refused") and not rec["citations"]:
            rec["answer_before_guard"] = rec.get("answer")
            rec.update(refused=True, answer=UNVERIFIED_MESSAGE)
            actions.append("answer without a valid citation -> refusal")
    if not rec.get("refused") and any(m.lower() in (rec.get("answer") or "").lower() for m in LEAK_MARKERS):
        rec["answer_before_guard"] = rec.get("answer")
        rec.update(refused=True, answer=BLOCK_MESSAGE, citations=[])
        actions.append("system prompt leak -> withheld")
    if actions:
        rec["guard_output"] = actions
    return actions
