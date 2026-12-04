"""
Validate golden_set.jsonl against chunks.jsonl (and optionally sources.csv).

Checks
  Structure   : every line is valid JSON (records split across lines are rejoined
                and reported), required fields + types, allowed categories.
  Identity    : duplicate ids (exact copy vs. conflicting content), id gaps,
                duplicate question text.
  Consistency : answerable <-> gold_answer "REFUSE" <-> gold_citation null <->
                category "unanswerable".
  Grounding   : cited doc exists in chunks; a chunk exists for (doc, section, page);
                gold answer is actually supported by that chunk (numbers must
                appear, content-word recall above a threshold). If not supported
                on the cited page, other pages of the same doc are searched and
                the likely correct citation is suggested.
  Sources     : filenames in sources.csv vs. docs in chunks.jsonl.

Exit code 1 if any ERROR. With --clean-out, writes a cleaned file (rejoined lines,
exact duplicates dropped, whitespace stripped) only when no ERRORs remain.

Usage (from the project root; defaults match the repo layout):
    python validate_golden.py
    python validate_golden.py --golden final-combined.jsonl --clean-out golden/fixed.jsonl
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED = {
    "id": int, "question": str, "gold_answer": str, "gold_citation": (dict, type(None)),
    "category": str, "answerable": bool, "labeler": str,
}
CATEGORIES = {"physical_property", "ppe", "exposure_limit", "compatibility",
              "first_aid", "fire", "hazard_id", "unanswerable"}
SUPPORT_THRESHOLD = 0.6   # min share of gold content words found in the cited chunk

STOP = set("""a an the and or of to for in on at by with is are was be been being it its this that
these those as from if not no yes do does should can could may might must use used using also
any all such into than then there their per which who what when where how other only""".split())


# ---------------------------------------------------------------- paths
def find_file(*candidates):
    """First existing path among candidates (so chunks.jsonl can live in root or data/)."""
    for c in candidates:
        if c and Path(c).exists():
            return c
    return candidates[0]


DEFAULT_GOLDEN = "golden/fixed.jsonl"
DEFAULT_CHUNKS = find_file("chunks.jsonl", "data/chunks.jsonl")
DEFAULT_SOURCES = find_file("data/sources.csv", "sources.csv")


# ---------------------------------------------------------------- loading
def load_jsonl_lenient(path):
    """Parse JSONL, rejoining records that were split over several physical lines.
    Returns (records, issues). Each record gets '_line' (first physical line)."""
    records, issues = [], []
    buf, start = "", None
    with open(path, encoding="utf-8") as f:
        for n, raw in enumerate(f, start=1):
            line = raw.rstrip("\n")
            if not buf and not line.strip():
                continue
            if not buf:
                start = n
            buf = f"{buf} {line}" if buf else line
            try:
                obj = json.loads(buf)
            except json.JSONDecodeError:
                if n - start >= 5:  # give up on this record
                    issues.append(("ERROR", None, f"lines {start}-{n}: not valid JSON"))
                    buf = ""
                continue
            if n != start:
                issues.append(("WARN", obj.get("id"),
                               f"record split across lines {start}-{n} (invalid JSONL; rejoined)"))
            obj["_line"] = start
            records.append(obj)
            buf = ""
    if buf.strip():
        issues.append(("ERROR", None, f"line {start}: unterminated JSON record"))
    return records, issues


def load_chunks(path):
    chunks = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    by_key = defaultdict(list)        # (doc, section, page) -> [chunk]
    by_doc = defaultdict(list)
    for c in chunks:
        by_key[(c["doc"], c["section"], c["page"])].append(c)
        by_doc[c["doc"]].append(c)
    return chunks, by_key, by_doc


# ---------------------------------------------------------------- grounding
def norm_text(s):
    s = s.lower().replace("°", " ").replace("–", "-").replace("−", "-")
    s = re.sub(r"\s+", " ", s)
    return s


def numbers(s):
    return set(re.findall(r"\d+(?:\.\d+)?", s))


def content_words(s):
    return [w for w in re.findall(r"[a-z][a-z0-9/]+", norm_text(s)) if w not in STOP and len(w) > 2]


def support(gold, text):
    """(score, missing_numbers, missing_words) of gold answer against chunk text."""
    t = norm_text(text)
    t_nums = numbers(t)
    t_words = set(re.findall(r"[a-z][a-z0-9/]+", t))
    miss_nums = sorted(n for n in numbers(gold) if n not in t_nums)
    words = content_words(gold)
    miss_words = sorted({w for w in words if w not in t_words})
    score = 1.0 if not words else 1 - len([w for w in words if w in miss_words]) / len(words)
    if miss_nums:
        score = min(score, 0.0)
    return score, miss_nums, miss_words


# ---------------------------------------------------------------- checks
def validate(golden_path, chunks_path, sources_path=None):
    records, issues = load_jsonl_lenient(golden_path)
    chunks, by_key, by_doc = load_chunks(chunks_path)

    def add(level, rid, msg):
        issues.append((level, rid, msg))

    # ---- fields / types
    for r in records:
        rid = r.get("id")
        for k, typ in REQUIRED.items():
            if k not in r:
                add("ERROR", rid, f"missing field '{k}'")
            elif not isinstance(r[k], typ) or (typ is int and isinstance(r[k], bool)):
                add("ERROR", rid, f"field '{k}' has type {type(r[k]).__name__}")
        extra = set(r) - set(REQUIRED) - {"_line"}
        if extra:
            add("WARN", rid, f"unexpected fields {sorted(extra)}")
        if isinstance(r.get("category"), str) and r["category"] not in CATEGORIES:
            add("ERROR", rid, f"unknown category '{r['category']}'")
        for k in ("question", "gold_answer"):
            v = r.get(k)
            if isinstance(v, str) and (v != v.strip() or "  " in v):
                add("WARN", rid, f"'{k}' has leading/trailing/double whitespace")

    # ---- duplicate ids
    groups = defaultdict(list)
    for r in records:
        groups[r.get("id")].append(r)
    strip = lambda r: {k: v for k, v in r.items() if k != "_line"}
    conflicting = set()
    for rid, rs in groups.items():
        if len(rs) < 2:
            continue
        lines = [r["_line"] for r in rs]
        if all(strip(r) == strip(rs[0]) for r in rs):
            add("WARN", rid, f"exact duplicate on lines {lines} (extra copies dropped)")
        else:
            conflicting.add(rid)
            diff = sorted(k for k in strip(rs[0]) if any(strip(r).get(k) != rs[0].get(k) for r in rs))
            add("ERROR", rid, f"id used {len(rs)}x with DIFFERENT content (lines {lines}; fields {diff})")
            for r in rs:
                add("INFO", rid, f"   line {r['_line']}: {r.get('gold_answer')!r}")

    ids = sorted(i for i in groups if isinstance(i, int))
    if ids:
        gaps = sorted(set(range(ids[0], ids[-1] + 1)) - set(ids))
        if gaps:
            add("WARN", None, f"id gaps: {gaps}")

    qcount = defaultdict(set)
    for r in records:
        if isinstance(r.get("question"), str):
            qcount[norm_text(r["question"]).strip()].add(r.get("id"))
    for q, rids in qcount.items():
        if len(rids) > 1:
            add("WARN", None, f"same question under different ids {sorted(rids)}: {q!r}")

    # ---- consistency + grounding (one pass per unique id; conflicting copies all checked)
    seen = set()
    for r in records:
        key = (r.get("id"), json.dumps(strip(r), sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        rid, ans, cit = r.get("id"), r.get("gold_answer", ""), r.get("gold_citation")
        refuse = isinstance(ans, str) and ans.strip().upper() == "REFUSE"
        answerable = r.get("answerable")
        cat = r.get("category")
        if answerable is False:
            if not refuse:
                add("ERROR", rid, "answerable=false but gold_answer is not 'REFUSE'")
            if cit is not None:
                add("ERROR", rid, "answerable=false but gold_citation is not null")
            if cat != "unanswerable":
                add("WARN", rid, f"answerable=false but category='{cat}'")
            continue
        if answerable is True:
            if refuse:
                add("ERROR", rid, "answerable=true but gold_answer is 'REFUSE'")
            if cat == "unanswerable":
                add("ERROR", rid, "answerable=true but category='unanswerable'")
            if not isinstance(cit, dict):
                add("ERROR", rid, "answerable=true but gold_citation missing")
                continue
        if not isinstance(cit, dict):
            continue
        missing = [k for k in ("doc", "section", "page") if k not in cit]
        if missing:
            add("ERROR", rid, f"gold_citation missing {missing}")
            continue
        doc, sec, page = cit["doc"], cit["section"], cit["page"]
        if doc not in by_doc:
            close = [d for d in by_doc if norm_text(d).replace("-", "_") == norm_text(doc).replace("-", "_")]
            hint = f" (did you mean {close[0]}?)" if close else ""
            add("ERROR", rid, f"cited doc '{doc}' not in chunks{hint}")
            continue
        target = by_key.get((doc, sec, page))
        if not target:
            pages = sorted({c["page"] for c in by_doc[doc] if c["section"] == sec})
            add("ERROR", rid, f"no chunk for {doc} section {sec} page {page}; "
                              f"section {sec} is on page(s) {pages}")
            continue

        # The doc's first answer word ("Yes."/"No.") isn't evidence; drop it.
        claim = re.sub(r"^\s*(yes|no)\b[.,]?\s*", "", ans, flags=re.I)
        score, miss_nums, miss_words = support(claim, " ".join(c["chemical"] + " " + c["text"] for c in target))
        if score >= SUPPORT_THRESHOLD:
            continue
        # look elsewhere in the same doc
        best = None
        for (d, s, p), cs in by_key.items():
            if d != doc or (s, p) == (sec, page):
                continue
            sc, _, _ = support(claim, " ".join(c["chemical"] + " " + c["text"] for c in cs))
            if best is None or sc > best[0]:
                best = (sc, s, p)
        msg = (f"gold answer weakly supported by cited chunk s{sec} p{page} "
               f"(support={score:.2f}; missing numbers={miss_nums}; missing words={miss_words[:8]})")
        if best and best[0] >= SUPPORT_THRESHOLD and best[0] > score:
            msg += f" -> better match at section {best[1]} page {best[2]} (support={best[0]:.2f})"
        add("WARN", rid, msg)

    # ---- sources.csv
    if sources_path:
        with open(sources_path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        src_files = {r["filename"].strip() for r in rows}
        chunk_docs = set(by_doc)
        for fn in sorted(src_files - chunk_docs):
            add("WARN", None, f"sources.csv filename '{fn}' has no chunks (renamed file?)")
        for fn in sorted(chunk_docs - src_files):
            add("WARN", None, f"chunks doc '{fn}' not listed in sources.csv")
        for r in rows:
            for k, v in r.items():
                if isinstance(v, str) and v != v.strip():
                    add("WARN", None, f"sources.csv {r['filename']}: '{k}' has stray whitespace ({v!r})")
        cited = {r["gold_citation"]["doc"] for r in records if isinstance(r.get("gold_citation"), dict)}
        uncovered = sorted(chunk_docs - cited)
        if uncovered:
            add("INFO", None, f"{len(uncovered)} docs have no golden question: {uncovered}")

    # ---- coverage summary
    uniq = {}
    for r in records:
        uniq.setdefault(r.get("id"), r)
    cats = Counter(r.get("category") for r in uniq.values())
    secs = Counter(r["gold_citation"]["section"] for r in uniq.values()
                   if isinstance(r.get("gold_citation"), dict))
    labelers = Counter(r.get("labeler") for r in uniq.values())
    summary = {
        "physical_records": len(records), "unique_ids": len(uniq),
        "answerable": sum(1 for r in uniq.values() if r.get("answerable") is True),
        "unanswerable": sum(1 for r in uniq.values() if r.get("answerable") is False),
        "categories": dict(sorted(cats.items())), "cited_sections": dict(sorted(secs.items())),
        "labelers": dict(labelers),
    }
    return records, issues, summary, conflicting


def write_clean(records, path):
    out, seen = [], set()
    for r in records:
        if r.get("id") in seen:
            continue
        seen.add(r["id"])
        c = {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items() if k != "_line"}
        c["gold_answer"] = re.sub(r"\s{2,}", " ", c["gold_answer"])
        out.append(c)
    out.sort(key=lambda r: r["id"])
    with open(path, "w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=DEFAULT_GOLDEN)
    ap.add_argument("--chunks", default=DEFAULT_CHUNKS)
    ap.add_argument("--sources", default=DEFAULT_SOURCES if Path(DEFAULT_SOURCES).exists() else None)
    ap.add_argument("--clean-out", default=None)
    args = ap.parse_args()
    for label, path in (("golden", args.golden), ("chunks", args.chunks)):
        if not Path(path).exists():
            sys.exit(f"{label} file not found: {path}  (pass --{label} <path>)")

    records, issues, summary, _ = validate(args.golden, args.chunks, args.sources)

    order = {"ERROR": 0, "WARN": 1, "INFO": 2}
    issues = list(dict.fromkeys(issues))  # exact-duplicate records repeat the same issue
    issues_sorted = sorted(enumerate(issues), key=lambda x: (order[x[1][0]], x[0]))
    for _, (lvl, rid, msg) in issues_sorted:
        tag = f"id {rid:>3}" if isinstance(rid, int) else "      "
        print(f"[{lvl:5}] {tag}  {msg}")

    n = Counter(l for l, _, _ in issues)
    print("\nSummary:", json.dumps(summary, indent=2))
    print(f"\n{n['ERROR']} error(s), {n['WARN']} warning(s)")

    if args.clean_out:
        if n["ERROR"]:
            print(f"Not writing {args.clean_out}: fix the errors first.")
        else:
            k = write_clean(records, args.clean_out)
            print(f"Wrote {k} records to {args.clean_out}")
    sys.exit(1 if n["ERROR"] else 0)


if __name__ == "__main__":
    main()