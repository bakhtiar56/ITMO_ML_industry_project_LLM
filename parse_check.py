"""Parsing quality of chunks.jsonl (block 3). Two parts:

1. auto    - checks every chunk with no human: section coverage, order, empty chunks, page numbers,
             and text coverage measured with a DIFFERENT PDF library (pypdfium2) than the parser
             (pdfplumber), so a parser bug cannot hide itself.
2. sample  - draws a random, stratified sample of chunks into parse_check/sheet.csv for a human
             to compare with the PDF;  summary - turns the filled sheet into accuracy + 95% CI.

  python parse_check.py auto                  # -> parse_check/auto.json
  python parse_check.py sample --n 30         # -> parse_check/sheet.csv (fill y/n columns)
  python parse_check.py summary               # -> parse_check/summary.json + table
"""
import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

CHUNKS, DATA, OUT = "data/chunks.jsonl", "data", Path("parse_check")
CHECKS = {
    "section_ok": "Does the text really belong to this section number (and title) in the PDF?",
    "page_ok": "Is the text on this page of the PDF?",
    "start_ok": "Does the chunk start where the section (or its continuation on this page) starts?",
    "end_ok": "Does it end where the section ends on this page (nothing cut off, nothing from the next section)?",
    "text_ok": "Is the text readable and faithful: values, units, table rows intact, no garbled characters?",
}
TOKEN = re.compile(r"[a-z0-9]+")
NOISE = re.compile(r"(Revision Date\s+\S+|Page\s+\d+\s*/\s*\d+|_{5,})", re.I)


def load_chunks(path=CHUNKS):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


# ---------------------------------------------------------------------------------- auto
def cmd_auto(a):
    import pypdfium2 as pdfium

    chunks = load_chunks(a.chunks)
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c["doc"]].append(c)
    rep = {"n_chunks": len(chunks), "n_docs": len(by_doc), "docs": {}}
    tot_pdf = tot_hit = 0
    problems = []
    for doc, cs in sorted(by_doc.items()):
        pdf = pdfium.PdfDocument(str(Path(a.data) / doc))
        n_pages = len(pdf)
        secs = sorted({c["section"] for c in cs})
        missing = [s for s in range(1, 17) if s not in secs]
        # order: walking chunks by page, section numbers must never go down
        seq = [c["section"] for c in sorted(cs, key=lambda c: (c["page"], c["section"]))]
        order_ok = all(x <= y for x, y in zip(seq, seq[1:]))
        bad_pages = [c["id"] for c in cs if not 1 <= c["page"] <= n_pages]
        short = [c["id"] for c in cs if len(c["text"].strip()) < 20]
        # leaked header of the NEXT section inside a chunk = boundary error
        leaked = [c["id"] for c in cs
                  if re.search(rf"(^|\n)\s*{c['section'] + 1}\.\s+[A-Z]", c["text"]) and c["section"] < 16]
        # text coverage per page: share of the PDF's words (pypdfium2) that the chunks of that page contain
        d_pdf = d_hit = 0
        for p in range(n_pages):
            raw = NOISE.sub(" ", pdf[p].get_textpage().get_text_range())
            words = Counter(TOKEN.findall(raw.lower()))
            have = Counter(TOKEN.findall(" ".join(c["text"] + " " + c["section_title"]
                                                   for c in cs if c["page"] == p + 1).lower()))
            # section header lines ("9. Physical and chemical properties") are dropped by design
            d_pdf += sum(words.values())
            d_hit += sum(min(n, have[w]) for w, n in words.items())
        cov = d_hit / d_pdf if d_pdf else None
        tot_pdf, tot_hit = tot_pdf + d_pdf, tot_hit + d_hit
        rep["docs"][doc] = {"chunks": len(cs), "pages": n_pages, "sections_missing": missing,
                            "order_ok": order_ok, "bad_pages": bad_pages, "short_chunks": short,
                            "next_header_leaked": leaked, "word_coverage": round(cov, 4) if cov else None}
        for kind, v in (("missing sections", missing), ("bad page", bad_pages), ("short", short), ("leaked header", leaked)):
            if v:
                problems.append(f"{doc}: {kind} {v}")
        if not order_ok:
            problems.append(f"{doc}: section order not monotonic")
    d = rep["docs"].values()
    rep["summary"] = {
        "docs_with_all_16_sections": sum(not x["sections_missing"] for x in d),
        "docs_section_order_ok": sum(x["order_ok"] for x in d),
        "chunks_with_invalid_page": sum(len(x["bad_pages"]) for x in d),
        "chunks_shorter_than_20_chars": sum(len(x["short_chunks"]) for x in d),
        "chunks_with_next_section_header_inside": sum(len(x["next_header_leaked"]) for x in d),
        "word_coverage_overall": round(tot_hit / tot_pdf, 4),
        "word_coverage_min_doc": min((x["word_coverage"] for x in d if x["word_coverage"]), default=None),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "auto.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(chunks)} chunks, {len(by_doc)} SDS")
    for k, v in rep["summary"].items():
        print(f"  {k:42} {v}" + (f" / {len(by_doc)}" if k.startswith("docs_") else ""))
    worst = sorted(((x["word_coverage"], k) for k, x in rep["docs"].items() if x["word_coverage"]))[:3]
    print("  lowest word coverage:", ", ".join(f"{k} {v:.1%}" for v, k in worst))
    for p in problems[:20]:
        print("  !", p)
    print(f"Saved {OUT / 'auto.json'}")


# ---------------------------------------------------------------------------------- sample
def cmd_sample(a):
    sheet = OUT / "sheet.csv"
    if sheet.exists() and not a.overwrite:
        raise SystemExit(f"{sheet} exists (may already be filled). Use --overwrite to replace it.")
    chunks = load_chunks(a.chunks)
    rng = random.Random(a.seed)
    # stratified: every section number is represented, then fill up at random
    by_sec = defaultdict(list)
    for c in chunks:
        by_sec[c["section"]].append(c)
    pick = [rng.choice(v) for _, v in sorted(by_sec.items())]
    rest = [c for c in chunks if c not in pick]
    rng.shuffle(rest)
    pick += rest[: max(0, a.n - len(pick))]
    rng.shuffle(pick)
    OUT.mkdir(exist_ok=True)
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "chunk_id", "pdf", "page", "section", "section_title", "text_start", "text_end",
                    "n_chars", *CHECKS, "notes"])
        for i, c in enumerate(pick, 1):
            t = " ".join(c["text"].split())
            w.writerow([i, c["id"], c["doc"], c["page"], c["section"], c["section_title"], t[:150], t[-150:],
                        len(c["text"]), *[""] * len(CHECKS), ""])
    print(f"Wrote {len(pick)} chunks to {sheet} (seed {a.seed}). For each row open the PDF at that page and fill"
          f" y or n in:")
    for k, q in CHECKS.items():
        print(f"  {k:11} {q}")
    print("Full chunk text:  python parse_check.py show <chunk_id>")


def cmd_show(a):
    c = next((c for c in load_chunks(a.chunks) if c["id"] == a.chunk_id), None)
    if not c:
        raise SystemExit(f"no chunk {a.chunk_id}")
    print(f"{c['doc']}  page {c['page']}  section {c['section']} {c['section_title']}\n{'-' * 70}\n{c['text']}")


# ---------------------------------------------------------------------------------- summary
def read_sheet(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1251", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.splitlines()[0]
    return list(csv.DictReader(text.splitlines(), delimiter=";" if first.count(";") > first.count(",") else ","))


def cmd_summary(a):
    rows = read_sheet(OUT / "sheet.csv")
    yes, no = {"y", "yes", "1", "true", "+"}, {"n", "no", "0", "false", "-"}
    res, unfilled = {}, Counter()
    for k in CHECKS:
        vals = [r.get(k, "").strip().lower() for r in rows]
        k_ok, k_n = sum(v in yes for v in vals), sum(v in yes | no for v in vals)
        unfilled[k] = len(vals) - k_n
        res[k] = {"n": k_n, "ok": k_ok, "accuracy": round(k_ok / k_n, 3) if k_n else None, "ci95": wilson(k_ok, k_n)}
    full = [r for r in rows if all(r.get(k, "").strip().lower() in yes | no for k in CHECKS)]
    all_ok = sum(all(r[k].strip().lower() in yes for k in CHECKS) for r in full)
    res["all_checks_ok"] = {"n": len(full), "ok": all_ok,
                            "accuracy": round(all_ok / len(full), 3) if full else None, "ci95": wilson(all_ok, len(full))}
    failures = [{"item": r["item"], "chunk_id": r["chunk_id"],
                 "failed": [k for k in CHECKS if r.get(k, "").strip().lower() in no], "notes": r.get("notes", "")}
                for r in rows if any(r.get(k, "").strip().lower() in no for k in CHECKS)]
    out = {"n_rows": len(rows), "checks": res, "failures": failures}
    if (OUT / "auto.json").exists():
        out["auto"] = json.loads((OUT / "auto.json").read_text(encoding="utf-8"))["summary"]
    (OUT / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"| check | correct | accuracy | 95% CI |\n|---|---|---|---|")
    for k, v in res.items():
        ci = f"{v['ci95'][0]:.2f}–{v['ci95'][1]:.2f}" if v["n"] else "-"
        acc = f"{v['accuracy']:.1%}" if v["n"] else "-"
        print(f"| {k} | {v['ok']}/{v['n']} | {acc} | {ci} |")
    if any(unfilled.values()):
        print("Unfilled cells:", {k: n for k, n in unfilled.items() if n})
    for f in failures:
        print(f"  item {f['item']} {f['chunk_id']}: failed {f['failed']} {f['notes']}")
    print(f"Saved {OUT / 'summary.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", default=CHUNKS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("auto")
    s.add_argument("--data", default=DATA)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("show")
    s.add_argument("chunk_id")
    sub.add_parser("summary")
    a = ap.parse_args()
    {"auto": cmd_auto, "sample": cmd_sample, "show": cmd_show, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()