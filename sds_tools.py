"""Read-only tools for the SDS agent (Version B).

Two tools, each with an explicit JSON contract (TOOL_SPECS) that is shown to the model and
enforced here before the tool runs:

  resolve_chemical(name)                    structured-data query over data/sources.csv plus the
                                            synonyms printed in each SDS (Section 1)
  search_sds(doc, query, section=None, k=3) BM25 restricted to ONE safety data sheet, optionally to
                                            one of the 16 standard SDS sections

Both tools only read local files: no side effects, nothing to approve. Every call returns a dict;
a call with bad arguments returns {"ok": false, "error": ...} instead of raising, so the model
can correct itself.
"""
import csv
import difflib
import json
import math
import re
from collections import Counter
from pathlib import Path

SOURCES = "data/sources.csv"
CHUNKS = "data/chunks.jsonl"

# The 16 sections are fixed by the GHS / OSHA HazCom SDS format, so routing to them is
# knowledge about the document type, not about our test questions.
SDS_SECTIONS = {
    1: "Identification", 2: "Hazard(s) identification", 3: "Composition / ingredients",
    4: "First-aid measures", 5: "Fire-fighting measures", 6: "Accidental release measures",
    7: "Handling and storage", 8: "Exposure controls / personal protection",
    9: "Physical and chemical properties", 10: "Stability and reactivity",
    11: "Toxicological information", 12: "Ecological information", 13: "Disposal considerations",
    14: "Transport information", 15: "Regulatory information", 16: "Other information",
}

# Common names that the SDS themselves do not list as synonyms. Kept deliberately tiny;
# every other alias comes from sources.csv or from the "Synonyms" line in Section 1.
COMMON_NAMES = {
    "bleach": "sodium_hypochlorite_fisher",
    "household bleach": "sodium_hypochlorite_fisher",
    "ammonia": "ammonium_hydroxide_fisher",          # corpus has only the aqueous solution
    "rubbing alcohol": "isopropanol_fisher",
}

# Synonyms printed in the SDS that are too short or too generic to match on their own.
SKIP_ALIASES = {"hex", "tol", "an", "ether", "peroxide", "carbamide peroxide", "smite",
                "no information available"}

TOOL_SPECS = [
    {
        "name": "resolve_chemical",
        "description": "Find which safety data sheet(s) in the collection cover a chemical. Accepts a "
                       "chemical name, common name, synonym or CAS number. Call it once per chemical. "
                       "An empty 'matches' list means the chemical is NOT in the collection.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string", "minLength": 2, "maxLength": 100,
                                    "description": "one chemical, e.g. 'caustic soda' or '7664-93-9'"}},
            "required": ["name"], "additionalProperties": False,
        },
        "returns": '{"ok": true, "query": str, "matches": [{"doc": str, "name": str, "cas": str, '
                   '"hazard_profile": str, "matched_alias": str, "match": "exact|contains|fuzzy"}]}',
    },
    {
        "name": "search_sds",
        "description": "Search inside ONE safety data sheet. Use the 'doc' value returned by "
                       "resolve_chemical. Give 'section' (1-16) when you know which SDS section "
                       "holds the answer; omit it to search the whole sheet.",
        "parameters": {
            "type": "object",
            "properties": {
                "doc": {"type": "string", "description": "e.g. 'acetone_fisher'"},
                "query": {"type": "string", "minLength": 2, "maxLength": 300},
                "section": {"type": "integer", "minimum": 1, "maximum": 16},
                "k": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
            },
            "required": ["doc", "query"], "additionalProperties": False,
        },
        "returns": '{"ok": true, "doc": str, "section": int|null, "results": [{"id": str, "section": int, '
                   '"section_title": str, "page": int, "score": float, "text": str}], "note": str}',
    },
]


def norm(s):
    s = (s or "").lower()
    s = re.sub(r"\(.*?\)", " ", s)                       # "(37%)", "(absolute)"
    s = re.sub(r"\b\d+(\.\d+)?\s*%|\bacs\b|\bhplc\b|\bcertified\b|\bgrade\b|\bplus\b", " ", s)
    s = re.sub(r"[^a-z0-9\- ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def check_args(spec, args):
    """Validate args against the JSON contract. Returns an error string or None."""
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    props, params = spec["parameters"]["properties"], spec["parameters"]
    for k in params["required"]:
        if k not in args:
            return f"missing required argument '{k}'"
    for k, v in args.items():
        if k not in props:
            return f"unknown argument '{k}' (allowed: {', '.join(props)})"
        p = props[k]
        if p["type"] == "string":
            if not isinstance(v, str):
                return f"'{k}' must be a string"
            if len(v.strip()) < p.get("minLength", 0) or len(v) > p.get("maxLength", 10**6):
                return f"'{k}' length must be {p.get('minLength', 0)}-{p.get('maxLength')}"
        if p["type"] == "integer":
            if isinstance(v, bool) or not (isinstance(v, int) or (isinstance(v, str) and v.strip().isdigit())):
                return f"'{k}' must be an integer"
            v = int(v)
            if not p.get("minimum", v) <= v <= p.get("maximum", v):
                return f"'{k}' must be between {p['minimum']} and {p['maximum']}"
    return None


TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(s):
    return TOKEN_RE.findall(s.lower())


class SDSTools:
    def __init__(self, sources=SOURCES, chunks=CHUNKS, max_chars=2500, k1=1.5, b=0.75, sanitize=False):
        self.max_chars = max_chars
        self.sanitize = sanitize          # guardrail: strip instruction-like sentences from returned text
        self.chunks = [json.loads(l) for l in open(chunks, encoding="utf-8") if l.strip()]
        self.docs = {}                                   # doc id -> sources.csv row
        for row in csv.DictReader(open(sources, encoding="utf-8-sig")):
            self.docs[Path(row["filename"]).stem] = row
        self.by_doc = {}
        for i, c in enumerate(self.chunks):
            self.by_doc.setdefault(Path(c["doc"]).stem, []).append(i)
        self._build_aliases()
        # BM25 with corpus-wide IDF, so scores mean the same thing whatever subset we search
        toks = [tokenize(f"{c['section_title']} {c['text']}") for c in self.chunks]
        self.tf = [Counter(t) for t in toks]
        self.len = [len(t) for t in toks]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(t for d in toks for t in set(d))
        n = len(toks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    # -------------------------------------------------------------- aliases
    def _build_aliases(self):
        self.alias = {}                                  # normalized alias -> set(doc)
        self.alias_source = {}

        def add(a, doc, src):
            a = norm(a)
            if len(a) < 3 or a in SKIP_ALIASES:
                return
            self.alias.setdefault(a, set()).add(doc)
            self.alias_source.setdefault(a, src)

        for doc, row in self.docs.items():
            add(row["chemical_name"], doc, "sources.csv")
            add(row["cas_number"], doc, "sources.csv")
            add(doc.replace("_fisher", "").replace("_", " "), doc, "filename")
        for c in self.chunks:
            doc = Path(c["doc"]).stem
            add(c["chemical"], doc, "sds product name")
            if c["section"] == 1:
                m = re.search(r"Synonyms?\s*:?\s*(.+)", c["text"])
                if m:
                    for syn in m.group(1).split("\n")[0].split(";"):
                        add(syn, doc, "sds synonyms")
        for a, doc in COMMON_NAMES.items():
            add(a, doc, "common name")

    # -------------------------------------------------------------- tool 1
    def resolve_chemical(self, name):
        q = norm(name)
        hits = {}                                         # doc -> (rank, alias, match type)

        def put(doc, rank, alias, how):
            if doc not in hits or rank < hits[doc][0]:
                hits[doc] = (rank, alias, how)

        if q in self.alias:
            for d in self.alias[q]:
                put(d, 0, q, "exact")
        if not hits:
            # an alias written inside the query, e.g. "37% hydrochloric acid solution"; longest alias first
            for a in sorted(self.alias, key=len, reverse=True):
                if re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", q):
                    for d in self.alias[a]:
                        put(d, 1, a, "contains")
        if not hits:
            for a in difflib.get_close_matches(q, list(self.alias), n=3, cutoff=0.85):   # typos
                for d in self.alias[a]:
                    put(d, 2, a, "fuzzy")
        matches = []
        for doc, (rank, alias, how) in sorted(hits.items(), key=lambda x: (x[1][0], x[0]))[:5]:
            row = self.docs[doc]
            matches.append({"doc": doc, "name": row["chemical_name"], "cas": row["cas_number"],
                            "hazard_profile": row["hazard_profile"], "matched_alias": alias, "match": how})
        out = {"ok": True, "query": name, "matches": matches}
        if not matches:
            out["note"] = f"No safety data sheet for '{name}' in this collection of {len(self.docs)} SDS."
        elif len({m['doc'] for m in matches}) > 1:
            out["note"] = "Several SDS match this name; check each one that is relevant."
        return out

    # -------------------------------------------------------------- tool 2
    def _score(self, q, i):
        tf, s = self.tf[i], 0.0
        for t in q:
            if t in tf:
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s

    def search_sds(self, doc, query, section=None, k=3):
        doc = Path(str(doc)).stem                          # accept "acetone_fisher.pdf" too
        if doc not in self.by_doc:
            close = difflib.get_close_matches(doc, list(self.by_doc), n=3, cutoff=0.6)
            return {"ok": False, "error": f"unknown doc '{doc}'. Use the 'doc' value from resolve_chemical"
                                          + (f"; did you mean {close}?" if close else ".")}
        k = int(k or 3)
        section = int(section) if section not in (None, "") else None
        idx = self.by_doc[doc]
        if section is not None:
            idx = [i for i in idx if self.chunks[i]["section"] == section]
            if not idx:
                return {"ok": True, "doc": doc, "section": section, "results": [],
                        "note": f"This SDS has no Section {section} text in the collection."}
        q = tokenize(query)
        ranked = sorted(idx, key=lambda i: (-self._score(q, i), self.chunks[i]["page"]))[:k]
        results = []
        for i in ranked:
            c = self.chunks[i]
            text = c["text"] if len(c["text"]) <= self.max_chars else c["text"][: self.max_chars] + " ..."
            if self.sanitize:
                from guardrails import sanitize_text
                text, _ = sanitize_text(text)
            results.append({"id": c["id"], "section": c["section"], "section_title": c["section_title"],
                            "page": c["page"], "score": round(self._score(q, i), 3), "text": text})
        out = {"ok": True, "doc": doc, "section": section, "results": results}
        if section is not None and len(idx) > k:
            out["note"] = f"Section {section} has {len(idx)} chunks; showing the best {k}."
        return out

    # -------------------------------------------------------------- dispatcher
    def call(self, name, args):
        spec = next((s for s in TOOL_SPECS if s["name"] == name), None)
        if not spec:
            return {"ok": False, "error": f"unknown tool '{name}'. Tools: {[s['name'] for s in TOOL_SPECS]}"}
        err = check_args(spec, args)
        if err:
            return {"ok": False, "error": f"{name}: {err}"}
        try:
            return getattr(self, name)(**args)
        except Exception as e:                             # never crash the agent loop
            return {"ok": False, "error": f"{name} failed: {type(e).__name__}: {e}"}


# For native tool calling only: models like gpt-oss deliver their answer as a tool call too. Without a
# declared tool for it they invent one (e.g. "json") and the API rejects the call. Same contract as the
# {"final": {...}} object of the JSON protocol.
FINAL_SPEC = {
    "name": "final",
    "description": "Submit your final answer (or refusal). Call it exactly once, when you are done.",
    "parameters": {
        "type": "object",
        "properties": {
            "refused": {"type": "boolean"},
            "answer": {"type": "string"},
            "citations": {"type": "array", "items": {"type": "string"},
                          "description": "chunk ids returned by search_sds; empty when refused"},
        },
        "required": ["refused", "answer", "citations"], "additionalProperties": False,
    },
}


def openai_tools(include_final=True):
    """TOOL_SPECS (+ the final-answer tool) in the OpenAI `tools` format, for native function calling."""
    specs = TOOL_SPECS + ([FINAL_SPEC] if include_final else [])
    return [{"type": "function", "function": {"name": s["name"], "description": s["description"],
                                              "parameters": s["parameters"]}} for s in specs]


def tools_prompt_block():
    """Tool contracts + section map, rendered for the system prompt."""
    lines = ["Tools (call exactly one per reply):"]
    for s in TOOL_SPECS:
        lines.append(f"\n{s['name']}: {s['description']}\n  arguments: {json.dumps(s['parameters']['properties'])}"
                     f"\n  required: {s['parameters']['required']}\n  returns: {s['returns']}")
    lines.append("\nStandard SDS sections: " + "; ".join(f"{k} {v}" for k, v in SDS_SECTIONS.items()))
    return "\n".join(lines)
