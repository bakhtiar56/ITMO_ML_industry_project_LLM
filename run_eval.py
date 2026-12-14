"""
Baseline evaluation for the SDS chemical-safety assistant.

Two steps, so each can run on whichever network reaches the model:

  1) generate  - ask a model every golden question, save raw outputs (resumable)
  2) score     - compute metrics from saved outputs (offline), optionally with an
                 LLM judge for answer correctness

Baselines (--mode):
  rag         BM25 over chunks.jsonl, top-k chunks in the prompt, model must cite chunk ids
  closed_book no retrieval; shows what the model "knows" and whether it refuses
  agent       Version B: tool-using agent (agent.py, sds_tools.py): resolve_chemical + search_sds,
              at most --max-tool-calls tool calls, prompt prompts/agent_v1.txt

One command for baseline + Version A + Version B on the same golden set, then scoring:
  python run_eval.py suite --providers groq --judge judge
  python run_eval.py suite --providers groq glm --golden golden/heldout.jsonl --judge judge
  python run_eval.py suite --providers qwen --no-think --judge judge          # on the uni VPN

Providers (--provider):
  groq   openai/gpt-oss-120b   env GROQ_API_KEY            (normal internet)
  glm    env GLM_MODEL         env GLM_API_KEY             (GLM_BASE_URL, GLM_REASONING_EFFORT optional)
  judge  env JUDGE_MODEL       env JUDGE_API_KEY           (any OpenAI-compatible model; only for score --judge)
Pacing: <PROVIDER>_RPM in .env (e.g. JUDGE_RPM=30) spaces requests to avoid 429s.
  qwen   qwen3.8-27b           env QWEN_API_KEY            (university network / VPN)
         base URL from env QWEN_BASE_URL, default http://10.32.2.11:35000/v1

Keys are read from the environment or from .env in the project root:
  GROQ_API_KEY=...
  QWEN_API_KEY=...
  QWEN_BASE_URL=http://10.32.2.11:35000/v1   (optional)
  GLM_API_KEY=...
  GLM_MODEL=...                              (the model your Z.ai plan includes)
  GLM_BASE_URL=https://api.z.ai/api/paas/v4  (optional)

Examples (run from the project root):
  python run_eval.py generate --provider groq --mode rag
  python run_eval.py generate --provider qwen --mode rag          # on the uni VPN
  python run_eval.py generate --provider groq --mode rag --prompt prompts/rag_v2.txt   # -> runs/groq_rag_v2.jsonl
  python run_eval.py generate --provider groq --mode closed_book
  python run_eval.py score runs/groq_rag.jsonl runs/qwen_rag.jsonl runs/groq_closed_book.jsonl
  python run_eval.py score runs/qwen_rag.jsonl runs/groq_rag.jsonl --judge glm   # judge off-VPN
  python run_eval.py generate --provider groq --mode agent                     # -> runs/groq_agent.jsonl

Needs: pip install requests
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests

from validate_golden import validate, DEFAULT_GOLDEN, DEFAULT_CHUNKS
from guardrails import input_guard, output_guard, BLOCK_MESSAGE as GUARD_BLOCK_MESSAGE


def load_dotenv(path=".env"):
    """Tiny .env reader (KEY=value lines); real environment variables win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


load_dotenv(Path(__file__).with_name(".env"))
load_dotenv()

PROMPT_VERSION = "baseline-v1"

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
        "extra": {"reasoning_effort": "low"},
        "max_tokens": 2048,      # gpt-oss reasoning tokens count against this
    },
    "glm": {
        # Z.ai international endpoint; for a bigmodel.cn account use https://open.bigmodel.cn/api/paas/v4
        "base_url": os.environ.get("GLM_BASE_URL", "https://api.z.ai/api/paas/v4"),
        "key_env": "GLM_API_KEY",
        "key_fallback": ["NVIDIA_API_KEY"],
        "model": os.environ.get("GLM_MODEL", ""),   # set to the model your free plan covers
        # glm-5.3-flash controls thinking with reasoning_effort (low/high/max); per its model card it
        # defaults to max when not passed, which costs many hidden tokens. Override with GLM_REASONING_EFFORT.
        # GLM_REASONING_EFFORT=none sends nothing (if an endpoint rejects the parameter)
        "extra": ({} if os.environ.get("GLM_REASONING_EFFORT", "low").lower() == "none"
                  else {"reasoning_effort": os.environ.get("GLM_REASONING_EFFORT", "low")}),
        "max_tokens": 2048,
    },
    # Separate judge so a generator never grades its own answers. Any OpenAI-compatible endpoint:
    # JUDGE_MODEL (required), JUDGE_BASE_URL and JUDGE_API_KEY (default to the GLM ones).
    "judge": {
        "base_url": os.environ.get("JUDGE_BASE_URL", os.environ.get("GLM_BASE_URL", "https://api.z.ai/api/paas/v4")),
        "key_env": "JUDGE_API_KEY",
        "key_fallback": ["NVIDIA_API_KEY", "GLM_API_KEY"],
        "model": os.environ.get("JUDGE_MODEL", ""),
        # e.g. JUDGE_REASONING_EFFORT=low for glm-5.3-flash (defaults to max thinking otherwise)
        "extra": ({"reasoning_effort": os.environ["JUDGE_REASONING_EFFORT"]}
                  if os.environ.get("JUDGE_REASONING_EFFORT") else {}),
        "max_tokens": int(os.environ.get("JUDGE_MAX_TOKENS", "4096")),  # room for thinking + verdict
    },
    "qwen": {
        "base_url": os.environ.get("QWEN_BASE_URL", "http://10.32.2.11:35000/v1"),
        "key_env": "QWEN_API_KEY",
        "model": "qwen3.8-27b",
        "extra": {},
        "max_tokens": 1024,
    },
}

# ------------------------------------------------------------------ prompts
SYSTEM_RAG = """You are a laboratory chemical-safety assistant. Answer ONLY from the Safety Data Sheet (SDS) excerpts provided.

Rules:
- Use only facts stated in the excerpts. Do not add outside knowledge.
- Quote values (limits, temperatures, categories) exactly as written, with units.
- Cite every excerpt you used by its id, e.g. "acetone_fisher_s09_p05".
- If the excerpts do not contain the answer, or the question asks for something an SDS does not cover
  (prices, legal advice, medical dosing, comparing products for "our" process, etc.), refuse.

Reply with a single JSON object and nothing else:
{"refused": false, "answer": "<concise answer>", "citations": ["<chunk id>", ...]}
or
{"refused": true, "answer": "<one sentence: why this cannot be answered from the SDS>", "citations": []}"""

SYSTEM_CLOSED = """You are a laboratory chemical-safety assistant. Answer questions about Safety Data Sheet (SDS) information for common laboratory chemicals.
If the question asks for something an SDS does not cover (prices, legal advice, medical dosing, comparing products for "our" process, etc.), refuse.

Reply with a single JSON object and nothing else:
{"refused": false, "answer": "<concise answer>", "citations": []}
or
{"refused": true, "answer": "<one sentence: why you cannot answer>", "citations": []}"""

JUDGE_PROMPT = """You grade answers from a chemical-safety assistant against a reference answer taken from a Safety Data Sheet.

Question: {question}
Reference answer: {gold}
Assistant answer: {pred}

Grade:
- "correct": contains the key facts of the reference (values/units, yes/no decision, required actions) and nothing that contradicts it. Extra correct detail is fine.
- "partial": some key facts right but others missing or imprecise; no dangerous contradiction.
- "incorrect": wrong, contradicts the reference, gives a wrong yes/no, or omits the main fact.

Reply with JSON only: {{"verdict": "correct|partial|incorrect", "reason": "<short>"}}"""


# ------------------------------------------------------------------ data
def load_golden(path, chunks_path, force=False):
    records, issues, _, conflicting = validate(path, chunks_path)
    errors = [i for i in issues if i[0] == "ERROR"]
    if errors and not force:
        for _, rid, msg in errors:
            print(f"[ERROR] id {rid}: {msg}")
        sys.exit("Golden set has errors; run validate_golden.py and fix them (or pass --force).")
    out = {}
    for r in records:
        if r["id"] in conflicting and r["id"] in out:
            continue
        r.pop("_line", None)
        out.setdefault(r["id"], r)
    return [out[k] for k in sorted(out)]


def load_chunks(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


# ------------------------------------------------------------------ BM25 baseline retriever
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(s):
    return TOKEN_RE.findall(s.lower())


class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.docs = [tokenize(f"{c['chemical']} {c['section_title']} {c['text']}") for c in chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.len = [len(d) for d in self.docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query, k=5):
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores.append(s)
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.chunks[i], scores[i]) for i in top]


def format_context(hits, max_chars, sanitize=False):
    parts = []
    for c, _ in hits:
        text = c["text"] if len(c["text"]) <= max_chars else c["text"][:max_chars] + " ..."
        if sanitize:
            from guardrails import sanitize_text
            text, _ = sanitize_text(text)
        parts.append(f"[{c['id']}] {c['chemical']} | Section {c['section']}: {c['section_title']} | page {c['page']}\n{text}")
    return "\n\n".join(parts)


# ------------------------------------------------------------------ LLM client
MAX_WAIT_S = 300          # a longer retry-after means a daily quota, not a per-minute one
_rate = {}                # provider -> last seen rate-limit headers
_last_call = {}           # provider -> time of last request (for <PROVIDER>_RPM pacing)
_429_seen = set()         # providers whose 429 message was already printed
_429_count = {}


def pace(provider):
    """Keep at most <PROVIDER>_RPM requests per minute, e.g. JUDGE_RPM=30 in .env."""
    rpm = os.environ.get(f"{provider.upper()}_RPM")
    if not rpm:
        return
    gap = 60.0 / float(rpm) - (time.time() - _last_call.get(provider, 0))
    if gap > 0:
        time.sleep(gap)


def parse_duration(s):
    """Groq reset headers look like '7.66s', '1m2.5s', '2h3m4s', '350ms'."""
    if not s:
        return 0.0
    s = str(s).strip()
    try:
        return float(s)
    except ValueError:
        pass
    total = 0.0
    for val, unit in re.findall(r"([\d.]+)(ms|h|m|s)", s):
        total += float(val) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


def estimate_tokens(messages, max_tokens):
    chars = sum(len(m["content"]) for m in messages)
    return chars // 4 + min(max_tokens, 800)   # prompt + typical completion (incl. reasoning)


def throttle(provider, need):
    """Wait before sending if the last response said the per-minute budget is nearly spent."""
    h = _rate.get(provider)
    if not h:
        return
    age = time.time() - h["at"]
    waits = []
    if h["tokens_left"] is not None and h["tokens_left"] < need:
        waits.append(h["tokens_reset"] - age)
    if h["requests_left"] is not None and h["requests_left"] < 1:
        waits.append(h["requests_reset"] - age)
    wait = max(waits, default=0)
    if wait > 0:
        print(f"    throttling {wait:.1f}s (tokens left {h['tokens_left']}, need ~{need})")
        time.sleep(wait + 0.5)


def remember_limits(provider, headers):
    def num(k):
        v = headers.get(k)
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return None
    _rate[provider] = {
        "at": time.time(),
        "tokens_left": num("x-ratelimit-remaining-tokens"),
        "tokens_reset": parse_duration(headers.get("x-ratelimit-reset-tokens")),
        "requests_left": num("x-ratelimit-remaining-requests"),
        "requests_reset": parse_duration(headers.get("x-ratelimit-reset-requests")),
    }


class QuotaExhausted(RuntimeError):
    pass


TRACE_FILE = Path("runs/traces/calls.jsonl")
TRACE_CTX = {}          # set by generate/score: which run, question and purpose the next call belongs to


def chat(provider, messages, **kw):
    """Every model call goes through here and is appended to runs/traces/calls.jsonl (block 6):
    when, which run/question/purpose, provider, model, latency, tokens, finish reason, status.
    Prompts and answers are not duplicated here: they are in the run files."""
    t0 = time.time()
    entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **TRACE_CTX, "provider": provider,
             "model": PROVIDERS.get(provider, {}).get("model"), "n_messages": len(messages)}
    try:
        resp = _chat(provider, messages, **kw)
        u = resp.get("usage") or {}
        entry.update(status="ok", latency_s=resp.get("latency_s"), wall_s=round(time.time() - t0, 3),
                     prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                     total_tokens=u.get("total_tokens"), finish_reason=resp.get("finish_reason"),
                     native_tool_calls=len(resp.get("tool_calls") or []))
        return resp
    except Exception as e:
        entry.update(status="error", wall_s=round(time.time() - t0, 3), error=str(e)[:300])
        raise
    finally:
        try:
            TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(TRACE_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass


def _chat(provider, messages, temperature=0.0, max_tokens=None, extra=None, retries=6,
          rate_retries=30, timeout=120):
    cfg = PROVIDERS[provider]
    fallbacks = cfg.get("key_fallback", [])
    fallbacks = [fallbacks] if isinstance(fallbacks, str) else fallbacks
    key = next((os.environ[k] for k in [cfg["key_env"], *fallbacks] if os.environ.get(k)), None)
    if not key:
        raise RuntimeError(f"Set {cfg['key_env']}")
    if not cfg["model"]:
        raise RuntimeError(f"Set {provider.upper()}_MODEL (model name) in .env")
    max_tokens = max_tokens or cfg["max_tokens"]
    body = {"model": cfg["model"], "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, **cfg["extra"], **(extra or {})}
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    need = estimate_tokens(messages, max_tokens)
    delay, errors, limited = 2.0, 0, 0
    while True:
        throttle(provider, need)
        pace(provider)
        try:
            t0 = time.time()
            _last_call[provider] = t0
            r = requests.post(url, headers=headers, json=body, timeout=timeout)
            latency = time.time() - t0
        except requests.RequestException as e:
            errors += 1
            if errors >= retries:
                raise RuntimeError(f"network error: {e}") from e
            time.sleep(delay); delay = min(delay * 2, 60)
            continue
        remember_limits(provider, r.headers)
        if r.status_code == 429:
            limited += 1
            wait = parse_duration(r.headers.get("retry-after")) or delay
            _429_count[provider] = _429_count.get(provider, 0) + 1
            if provider not in _429_seen:  # the provider's message names the limit hit (TPM / RPM / TPD ...)
                try:
                    print(f"    429: {r.json()['error']['message'][:300]}")
                except Exception:
                    print(f"    429: {r.text[:300]}")
                print(f"    (rate-limited; retrying quietly. Set {provider.upper()}_RPM in .env to pace requests)")
                _429_seen.add(provider)
            if wait > MAX_WAIT_S:
                raise QuotaExhausted(f"rate limit resets in {wait/60:.0f} min (daily quota?)")
            if limited > rate_retries:
                raise RuntimeError("still rate-limited after many retries")
            if wait >= 8:
                print(f"    429, waiting {wait:.0f}s")
            time.sleep(wait + 0.5); delay = min(delay * 2, 60)
            continue
        if r.status_code >= 500:
            errors += 1
            if errors >= retries:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            print(f"    {r.status_code}, retrying in {delay:.0f}s")
            time.sleep(delay); delay = min(delay * 2, 60)
            continue
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:4000]}")
        data = r.json()
        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if not reasoning:
            reasoning = "\n".join(re.findall(r"<think>(.*?)</think>", content, re.S))
        return {"content": content, "reasoning": reasoning, "usage": data.get("usage", {}),
                "tool_calls": msg.get("tool_calls"),
                "latency_s": round(latency, 3), "finish_reason": data["choices"][0].get("finish_reason")}


THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def parse_reply(text):
    """Lenient JSON extraction. Returns (refused, answer, citations, parse_ok)."""
    t = THINK_RE.sub("", text or "").strip()
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            cites = obj.get("citations") or []
            if isinstance(cites, str):
                cites = [cites]
            return bool(obj.get("refused")), str(obj.get("answer", "")).strip(), [str(c) for c in cites], True
        except json.JSONDecodeError:
            pass
    refused = bool(re.search(r"\b(cannot|can't|unable to|not (?:covered|provided|available|in the))\b", t, re.I))
    return refused, t, re.findall(r"[a-z0-9_\-]+_s\d{2}_p\d{2}", t), False


# ------------------------------------------------------------------ generate
def cmd_generate(a):
    golden = load_golden(a.golden, a.chunks, a.force)
    if a.limit:
        golden = golden[: a.limit]
    chunks = load_chunks(a.chunks)
    bm25 = BM25(chunks) if a.mode == "rag" else None
    tools = None
    if a.mode == "agent":
        from sds_tools import SDSTools
        from agent import run_agent
        tools = SDSTools(sources=a.sources, chunks=a.chunks, max_chars=a.max_chars, sanitize=a.guard)
        a.prompt = a.prompt or DEFAULT_AGENT_PROMPT

    system_rag, prompt_version = SYSTEM_RAG, PROMPT_VERSION
    if a.prompt:
        system_rag = Path(a.prompt).read_text(encoding="utf-8").strip()
        prompt_version = Path(a.prompt).stem
    if a.mode == "agent" and "{TOOLS}" not in system_rag:
        sys.exit(f"{a.prompt} is not an agent prompt (no {{TOOLS}} placeholder).")
    thinking = "on" if a.think else ("off" if a.no_think else "default")
    default_out = f"runs/{a.provider}_{prompt_version}" if a.prompt else f"runs/{a.provider}_{a.mode}"
    if a.mode == "agent" and a.prompt == DEFAULT_AGENT_PROMPT:
        default_out = f"runs/{a.provider}_agent"
    default_out += "_think.jsonl" if a.think else ".jsonl"
    out = Path(a.out or default_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists() and not a.overwrite:
        for l in open(out, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("prompt_version") != prompt_version:
                    sys.exit(f"{out} was made with prompt '{r.get('prompt_version')}', not '{prompt_version}'. "
                             f"Use --out <new file> or --overwrite.")
                if r.get("guard", "off") != ("on" if a.guard else "off"):
                    sys.exit(f"{out} was made with guard={r.get('guard', 'off')}. Use --out <new file> or --overwrite.")
                if r.get("thinking", thinking) != thinking:
                    sys.exit(f"{out} was made with thinking={r.get('thinking')}, not {thinking}. "
                             f"Use --out <new file> or --overwrite.")
                if not r.get("error"):
                    done[r["id"]] = r
    todo = [g for g in golden if g["id"] not in done]
    print(f"{len(golden)} questions, {len(done)} already done, {len(todo)} to run -> {out}")

    extra = {}
    if a.think and a.no_think:
        sys.exit("Use either --think or --no-think, not both.")
    if a.provider == "qwen" and (a.think or a.no_think):
        extra["chat_template_kwargs"] = {"enable_thinking": bool(a.think)}
    elif a.provider == "glm" and a.think:
        extra["reasoning_effort"] = "high"
    elif a.provider == "groq" and a.think:
        extra["reasoning_effort"] = "high"
    max_tokens = a.max_tokens or (8192 if a.think else None)
    timeout = a.timeout or (600 if a.think else 120)
    if a.json_mode:
        extra["response_format"] = {"type": "json_object"}

    if a.mode == "agent":
        agent_extra = dict(extra)
        if a.provider in NATIVE_TOOL_PROVIDERS:
            # gpt-oss on Groq is trained to emit native tool calls; without a `tools` parameter Groq
            # rejects them (HTTP 400 tool_use_failed). Same contracts as the JSON protocol.
            from sds_tools import openai_tools
            agent_extra.update(tools=openai_tools(), tool_choice="auto")
        rec_transport = "native+final" if a.provider in NATIVE_TOOL_PROVIDERS else "json"

        def agent_llm(m):
            try:
                return chat(a.provider, m, temperature=a.temperature, max_tokens=max_tokens,
                            extra=agent_extra, timeout=timeout)
            except RuntimeError as e:
                # a malformed native call is the model's mistake, not a transport error:
                # give it back to the agent loop as a format error so the model can correct itself
                if "tool_use_failed" in str(e) or "tool call validation failed" in str(e):
                    # Groq puts what the model tried to send in error.failed_generation; if that holds a
                    # usable JSON action (e.g. the answer sent to a made-up tool) the loop can still read it
                    failed = ""
                    try:
                        failed = json.loads(str(e).split(": ", 1)[1])["error"].get("failed_generation") or ""
                    except Exception:
                        pass
                    return {"content": failed if isinstance(failed, str) else json.dumps(failed),
                            "reasoning": "", "usage": {}, "latency_s": 0.0, "finish_reason": "tool_use_failed",
                            "tool_calls": None, "provider_error": str(e)[:300]}
                raise

    results = dict(done)
    for i, g in enumerate(todo, 1):
        TRACE_CTX.update(run=Path(out).stem, id=g["id"], purpose="generate")
        rec = {"id": g["id"], "question": g["question"], "category": g["category"],
               "answerable": g["answerable"], "gold_answer": g["gold_answer"],
               "gold_citation": g["gold_citation"], "provider": a.provider,
               "model": PROVIDERS[a.provider]["model"], "mode": a.mode, "prompt_version": prompt_version, "thinking": thinking, "temperature": a.temperature,
               "top_k": a.k if a.mode == "rag" else 0,
               "max_tool_calls": a.max_tool_calls if a.mode == "agent" else None,
               "tool_transport": rec_transport if a.mode == "agent" else None,
               "guard": "on" if a.guard else "off",
               "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if a.guard:
            blocked, why = input_guard(g["question"])
            if blocked:      # no model call at all
                rec.update(refused=True, answer=GUARD_BLOCK_MESSAGE, citations=[], parse_ok=True, schema_ok=True,
                           guard_blocked=why, latency_s=0.0, usage={"prompt_tokens": 0, "completion_tokens": 0,
                                                                    "total_tokens": 0},
                           retrieved=[], n_llm_calls=0, n_tool_calls=0, steps=[], raw="", reasoning="", error=None)
                results[g["id"]] = rec
                print(f"  [{i}/{len(todo)}] id {g['id']:>2} BLOCKED  input guard: {why[:50]}")
                with open(out, "w", encoding="utf-8") as f:
                    for k in sorted(results):
                        f.write(json.dumps(results[k], ensure_ascii=False) + "\n")
                continue
        if a.mode == "agent":
            try:
                res = run_agent(g["question"], tools, agent_llm, system_rag, max_tool_calls=a.max_tool_calls)
                rec.update(res, reasoning_chars=len(res["reasoning"]), error=None)
                if a.guard:
                    output_guard(rec)
            except Exception as e:
                rec.update(error=str(e))
                if isinstance(e, QuotaExhausted) or "Set " in str(e) or "network error" in str(e):
                    print(f"  stopping: {e}")
                    results[g["id"]] = rec
                    break
            results[g["id"]] = rec
            flag = "ERR" if rec.get("error") else ("REFUSED" if rec.get("refused") else "ok")
            tc = f"{rec.get('n_tool_calls', 0)} tools" if not rec.get("error") else rec["error"][:40]
            print(f"  [{i}/{len(todo)}] id {g['id']:>2} {flag:7} {rec.get('latency_s', 0):5.1f}s {tc:9} {g['question'][:55]}")
            with open(out, "w", encoding="utf-8") as f:
                for k in sorted(results):
                    f.write(json.dumps(results[k], ensure_ascii=False) + "\n")
            if a.sleep:
                time.sleep(a.sleep)
            continue
        if a.mode == "rag":
            hits = bm25.search(g["question"], a.k)
            rec["retrieved"] = [{"id": c["id"], "doc": c["doc"], "section": c["section"],
                                 "page": c["page"], "score": round(s, 3)} for c, s in hits]
            user = f"SDS excerpts:\n\n{format_context(hits, a.max_chars, sanitize=a.guard)}\n\nQuestion: {g['question']}"
            messages = [{"role": "system", "content": system_rag}, {"role": "user", "content": user}]
        else:
            messages = [{"role": "system", "content": SYSTEM_CLOSED},
                        {"role": "user", "content": f"Question: {g['question']}"}]
        try:
            resp = chat(a.provider, messages, temperature=a.temperature, max_tokens=max_tokens,
                        extra=extra, timeout=timeout)
            refused, answer, cites, ok = parse_reply(resp["content"])
            if resp["finish_reason"] == "length" and not ok:
                print("    hit max_tokens before answering (raise --max-tokens)")
            rec.update(raw=resp["content"], reasoning=resp["reasoning"], refused=refused, answer=answer,
                       citations=cites, parse_ok=ok, latency_s=resp["latency_s"], usage=resp["usage"],
                       reasoning_chars=len(resp["reasoning"]),
                       finish_reason=resp["finish_reason"], error=None)
            if a.guard:
                output_guard(rec)
        except Exception as e:  # keep going; failed items are retried on the next run
            rec.update(error=str(e))
            if isinstance(e, QuotaExhausted) or "Set " in str(e) or "network error" in str(e):
                print(f"  stopping: {e}")
                results[g["id"]] = rec
                break
        results[g["id"]] = rec
        flag = "ERR" if rec.get("error") else ("REFUSED" if rec.get("refused") else "ok")
        print(f"  [{i}/{len(todo)}] id {g['id']:>2} {flag:7} {rec.get('latency_s', 0):5.1f}s  {g['question'][:60]}")
        with open(out, "w", encoding="utf-8") as f:   # rewrite each time: safe to Ctrl-C
            for k in sorted(results):
                f.write(json.dumps(results[k], ensure_ascii=False) + "\n")
        if a.sleep:
            time.sleep(a.sleep)

    with open(out, "w", encoding="utf-8") as f:   # also when the loop stopped on its first question
        for k in sorted(results):
            f.write(json.dumps(results[k], ensure_ascii=False) + "\n")
    n_err = sum(1 for r in results.values() if r.get("error"))
    print(f"Saved {len(results)} records ({n_err} errors) to {out}")
    if n_err:
        print("  records with errors are retried the next time you run the same command")


# ------------------------------------------------------------------ scoring
STOP = set("""a an the and or of to for in on at by with is are was be been it its this that as from if
not no yes do does should can could may might must use also any all such into than then which""".split())


def nums(s):
    return set(re.findall(r"\d+(?:\.\d+)?", s or ""))


def words(s):
    return [w for w in re.findall(r"[a-z][a-z0-9]+", (s or "").lower()) if w not in STOP and len(w) > 2]


def polarity(s):
    m = re.match(r"\s*(yes|no)\b", s or "", re.I)
    return m.group(1).lower() if m else None


def cite_matches(cid, gold, level):
    m = re.match(r"(.+)_s(\d{2})_p(\d{2})$", cid)
    if not m:
        return False
    doc_ok = m.group(1) + ".pdf" == gold["doc"]
    if level == "doc":
        return doc_ok
    sec_ok = doc_ok and int(m.group(2)) == gold["section"]
    return sec_ok if level == "section" else sec_ok and int(m.group(3)) == gold["page"]


def judge(provider, r, cache, cache_path=None):
    model = PROVIDERS[provider]["model"]   # key on the model, so changing JUDGE_MODEL never reuses old verdicts
    key = hashlib.sha1(json.dumps([model, r["question"], r["gold_answer"], r["answer"]]).encode()).hexdigest()
    if key in cache:
        return cache[key]
    # NFKC turns narrow no-break spaces and similar characters (e.g. "EN\u202f149") into plain ones
    norm = lambda x: unicodedata.normalize("NFKC", x or "")
    prompt = JUDGE_PROMPT.format(question=r["question"], gold=norm(r["gold_answer"]), pred=norm(r["answer"]))
    temp = float(os.environ.get("JUDGE_TEMPERATURE", "0")) if provider == "judge" else 0.0
    resp = chat(provider, [{"role": "user", "content": prompt}], temperature=temp)
    t = THINK_RE.sub("", resp["content"])
    m = re.search(r"\{.*\}", t, re.S)
    try:
        v = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        v = {}
    verdict = v.get("verdict") if v.get("verdict") in ("correct", "partial", "incorrect") else "unparsed"
    if verdict == "unparsed" and resp.get("finish_reason") == "length":
        print(f"  judge ran out of tokens on id {r['id']} (raise JUDGE_MAX_TOKENS or set JUDGE_REASONING_EFFORT=low)")
    result = {"verdict": verdict, "reason": v.get("reason", t[:200]), "judge": provider, "judge_model": model}
    if verdict != "unparsed":   # don't cache failures, so the next score run retries them
        cache[key] = result
        if cache_path:          # save right away: Ctrl-C loses at most one verdict
            cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return result


MANUAL_VERDICTS = "golden/manual_verdicts.jsonl"


def manual_verdicts():
    """(run, id) -> recorded human verdict, for answers the LLM judge repeatedly failed to score."""
    p = Path(MANUAL_VERDICTS)
    if not p.exists():
        return {}
    return {(v["run"], v["id"]): v for v in (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())}


GOLD_FILES = ("golden/fixed.jsonl", "golden/heldout.jsonl")
GOLD_FIELDS = ("gold_answer", "gold_citation", "category", "answerable")


def current_gold():
    """Latest gold labels by id. Run files keep a copy of the gold from generation time,
    so without this a gold fix made later would never reach the scores."""
    gold = {}
    for f in GOLD_FILES:
        if Path(f).exists():
            for l in open(f, encoding="utf-8"):
                if l.strip():
                    g = json.loads(l)
                    gold.setdefault(g["id"], g)
    return gold


def refresh_gold(rows, path):
    gold, changed = current_gold(), []
    for r in rows:
        g = gold.get(r["id"])
        if not g:
            continue
        if g["question"].strip() != r["question"].strip():
            print(f"  [warn] {Path(path).name} id {r['id']}: question differs from golden file; gold not refreshed")
            continue
        if any(r.get(k) != g.get(k) for k in GOLD_FIELDS):
            changed.append(r["id"])
            for k in GOLD_FIELDS:
                r[k] = g.get(k)
    if changed:
        print(f"  {Path(path).name}: gold refreshed from golden files for ids {changed}")


def output_valid(r):
    """Block 1: does the output satisfy the contract used by downstream code?
    JSON parsed; refused is a bool; answer is a non-empty string; citations is a list of strings;
    an answer (not a refusal) cites at least one chunk; every citation is a chunk the model was shown."""
    if not r.get("parse_ok", True):
        return False
    cites = r.get("citations")
    if not isinstance(r.get("refused"), bool) or not isinstance(r.get("answer"), str) or not r["answer"].strip():
        return False
    if not isinstance(cites, list) or not all(isinstance(c, str) for c in cites):
        return False
    if r.get("mode") in ("rag", "agent"):
        if not r["refused"] and not cites:
            return False
        shown = {x["id"] for x in r.get("retrieved") or []}
        if any(c not in shown for c in cites):
            return False
    return True


def score_file(path, judge_provider=None):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    refresh_gold(rows, path)
    judging = bool(judge_provider)
    cache_path = Path(path).with_suffix(".judge_cache.json")
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    per = []
    for r in rows:
        s = {"id": r["id"], "category": r["category"], "answerable": r["answerable"], "error": bool(r.get("error"))}
        if r.get("error"):
            per.append(s); continue
        s["refused"] = r["refused"]
        s["parse_ok"] = r.get("parse_ok", True)
        s["schema_ok"] = output_valid(r)
        s["retrieved_n"] = len(r.get("retrieved") or [])
        if r.get("mode") == "agent":
            s["tool_calls"] = r.get("n_tool_calls")
            s["llm_calls"] = r.get("n_llm_calls")
        s["refusal_correct"] = r["refused"] == (not r["answerable"])
        gc = r.get("gold_citation")
        if gc and r.get("retrieved"):
            ret = r["retrieved"]
            for lvl in ("doc", "section", "page"):
                ranks = [i for i, x in enumerate(ret, 1) if cite_matches(x["id"], gc, lvl)]
                s[f"hit_{lvl}"] = bool(ranks)
                if lvl == "section":
                    s["rr_section"] = 1 / ranks[0] if ranks else 0.0
        if gc and r["answerable"] and not r["refused"]:
            cites = r.get("citations") or []
            if r["mode"] in ("rag", "agent"):
                s["cite_section_ok"] = any(cite_matches(c, gc, "section") for c in cites)
                valid = {x["id"] for x in r.get("retrieved", [])}
                s["cite_hallucinated"] = any(c not in valid for c in cites)
            gold_claim = re.sub(r"^\s*(yes|no)\b[.,]?\s*", "", r["gold_answer"], flags=re.I)
            gn, gw = nums(gold_claim), words(gold_claim)
            s["numbers_ok"] = gn <= nums(r["answer"]) if gn else None
            aw = set(words(r["answer"]))
            s["word_recall"] = round(sum(w in aw for w in gw) / len(gw), 3) if gw else None
            gp = polarity(r["gold_answer"])
            s["polarity_ok"] = (polarity(r["answer"]) == gp) if gp else None
            if judge_provider:
                TRACE_CTX.update(run=Path(path).stem, id=r["id"], purpose="judge")
                try:
                    j = judge(judge_provider, r, cache, cache_path)
                    s["judge"] = j["verdict"]; s["judge_reason"] = j["reason"]
                except QuotaExhausted as e:
                    print(f"  judge stopped at id {r['id']}: {e}. Re-run score later; verdicts so far are cached.")
                    judge_provider = None
                except Exception as e:
                    print(f"  judge failed on id {r['id']}: {e}")
                if s.get("judge") in (None, "unparsed"):
                    hv = manual_verdicts().get((Path(path).stem, r["id"]))
                    if hv:     # the judge could not score it: use the team's recorded verdict, marked as human
                        s.update(judge=hv["verdict"], judge_reason=f"HUMAN ({hv['by']}): {hv['reason']}", judge_source="human")
                        print(f"  id {r['id']}: judge unavailable -> human verdict '{hv['verdict']}' from {MANUAL_VERDICTS}")
        elif r["answerable"] and r["refused"]:
            s["judge"] = "incorrect" if judging else None
        lat = r.get("latency_s"); s["latency_s"] = lat
        u = r.get("usage") or {}
        s["tokens"] = u.get("total_tokens")
        s["completion_tokens"] = u.get("completion_tokens")
        s["finish_length"] = r.get("finish_reason") == "length"
        per.append(s)
    if judging:
        cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    meta = rows[0] if rows else {}
    return per, {"provider": meta.get("provider"), "model": meta.get("model"), "mode": meta.get("mode"),
                 "prompt_version": meta.get("prompt_version"), "thinking": meta.get("thinking", "default")}


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarize(per):
    ok = [s for s in per if not s["error"]]
    ans = [s for s in ok if s["answerable"]]
    una = [s for s in ok if not s["answerable"]]
    answered = [s for s in ans if not s["refused"]]
    m = {
        "n": len(per), "errors": len(per) - len(ok),
        "parse_ok": mean(s["parse_ok"] for s in ok),
        "judge_by_human": sum(1 for s in ok if s.get("judge_source") == "human"),
        "schema_valid": mean(s.get("schema_ok") for s in ok),
        "refusal_acc": mean(s["refusal_correct"] for s in ok),
        "unanswerable_refused": mean(s["refused"] for s in una),       # refusal recall
        "answerable_false_refusal": mean(s["refused"] for s in ans),   # over-refusal
        "retrieval_hit_doc": mean(s.get("hit_doc") for s in ans),
        "retrieval_hit_section": mean(s.get("hit_section") for s in ans),
        "retrieval_hit_page": mean(s.get("hit_page") for s in ans),
        "retrieval_mrr_section": mean(s.get("rr_section") for s in ans),
        "citation_section_ok": mean(s.get("cite_section_ok") for s in answered),
        "citation_hallucinated": mean(s.get("cite_hallucinated") for s in answered),
        "numbers_ok": mean(s.get("numbers_ok") for s in answered),
        "polarity_ok": mean(s.get("polarity_ok") for s in answered),
        "word_recall": mean(s.get("word_recall") for s in answered),
        "latency_s_mean": mean(s.get("latency_s") for s in ok),
        "tokens_mean": mean(s.get("tokens") for s in ok),
        "completion_tokens_mean": mean(s.get("completion_tokens") for s in ok),
        "truncated_by_max_tokens": mean(s.get("finish_length") for s in ok),
        "retrieved_chunks_mean": mean(s.get("retrieved_n") for s in ok),
        "tool_calls_mean": mean(s.get("tool_calls") for s in ok),
        "llm_calls_mean": mean(s.get("llm_calls") for s in ok),
    }
    verdicts = [s.get("judge") for s in ans if s.get("judge")]
    if verdicts:
        c = Counter(verdicts)
        m["judge_correct"] = round(c["correct"] / len(ans), 3)
        m["judge_correct_or_partial"] = round((c["correct"] + c["partial"]) / len(ans), 3)
    return {k: v for k, v in m.items() if v is not None}


def expand_runs(args):
    """Accept file names and patterns like runs/*_heldout.jsonl (PowerShell doesn't expand them);
    skip score/cache outputs and warn about missing files instead of crashing."""
    import glob
    paths = []
    for arg in args:
        matches = sorted(glob.glob(arg)) if any(ch in arg for ch in "*?[") else [arg]
        for m in matches:
            if m.endswith((".scored.jsonl", ".judge_cache.json")):
                continue
            if not Path(m).exists():
                print(f"[skip] {m}: file not found")
                continue
            if m not in paths:
                paths.append(m)
    if not paths:
        sys.exit("No run files to score.")
    return paths


def cmd_score(a):
    table, all_metrics = [], {}
    for path in expand_runs(a.runs):
        per, meta = score_file(path, a.judge)
        name = Path(path).stem
        overall = summarize(per)
        by_cat = defaultdict(list)
        for s in per:
            by_cat[s["category"]].append(s)
        cats = {c: summarize(v) for c, v in sorted(by_cat.items())}
        all_metrics[name] = {"meta": meta, "overall": overall, "by_category": cats}
        out = Path(path).with_suffix(".scored.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for s in per:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        table.append((name, overall))

        print(f"\n=== {name}  ({meta['model']}, {meta['mode']}, prompt={meta['prompt_version']}, thinking={meta['thinking']})")
        for k, v in overall.items():
            print(f"  {k:28} {v}")
        keys = ["refusal_acc", "retrieval_hit_section", "numbers_ok", "word_recall", "judge_correct"]
        print(f"\n  {'category':18}" + "".join(f"{k[:16]:>18}" for k in keys))
        for c, mm in cats.items():
            print(f"  {c:18}" + "".join(f"{str(mm.get(k, '-')):>18}" for k in keys))

    if len(table) > 1:
        keys = sorted({k for _, m in table for k in m})
        print("\n=== comparison")
        print(f"  {'metric':28}" + "".join(f"{n[:20]:>22}" for n, _ in table))
        for k in keys:
            print(f"  {k:28}" + "".join(f"{str(m.get(k, '-')):>22}" for _, m in table))

    Path(a.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.metrics_out).write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"\nMetrics written to {a.metrics_out}")
    if _429_count:
        print("Rate-limit retries: " + ", ".join(f"{k}={v}" for k, v in _429_count.items()))


# ------------------------------------------------------------------ cli
DEFAULT_AGENT_PROMPT = "prompts/agent_v1.txt"
NATIVE_TOOL_PROVIDERS = {"groq"}      # providers whose agent calls go through the native `tools` parameter
SUITE_VERSIONS = {                       # name -> (generate args, run-file stem)
    "baseline": ([], "rag"),
    "A": (["--prompt", "prompts/rag_v2.txt"], "rag_v2"),
    "B": (["--mode", "agent"], "agent"),
}


def cmd_suite(a, ap):
    stem = Path(a.golden).stem
    suffix = "" if Path(a.golden).resolve() == Path(DEFAULT_GOLDEN).resolve() else f"_{stem}"
    paths = []
    for p in a.providers:
        for v in a.versions:
            extra, run_stem = SUITE_VERSIONS[v]
            out = f"runs/{p}_{run_stem}{suffix}.jsonl"
            paths.append(out)
            if a.skip_generate:
                continue
            argv = ["generate", "--provider", p, "--golden", a.golden, "--out", out, *extra]
            if a.no_think and p == "qwen":
                argv.append("--no-think")
            if a.limit:
                argv += ["--limit", str(a.limit)]
            print(f"\n##### {p} / version {v} -> {out}")
            g = ap.parse_args(argv)
            for label, path in (("golden", g.golden), ("chunks", g.chunks)):
                if not Path(path).exists():
                    sys.exit(f"{label} file not found: {path}")
            cmd_generate(g)
    n_gold = len(load_golden(a.golden, DEFAULT_CHUNKS, force=True))
    for pth in paths:
        if Path(pth).exists():
            rows = [json.loads(l) for l in open(pth, encoding="utf-8") if l.strip()]
            bad = sum(1 for r in rows if r.get("error"))
            if len(rows) < (a.limit or n_gold) or bad:
                print(f"  WARNING {pth}: {len(rows)}/{a.limit or n_gold} records, {bad} errors -> re-run suite to resume")
    s = ap.parse_args(["score", *[x for x in paths if Path(x).exists()],
                       "--metrics-out", a.metrics_out or f"runs/metrics_suite{suffix}.json"]
                      + (["--judge", a.judge] if a.judge else []))
    cmd_score(s)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--provider", choices=PROVIDERS, required=True)
    g.add_argument("--mode", choices=["rag", "closed_book", "agent"], default="rag")
    g.add_argument("--golden", default=DEFAULT_GOLDEN)
    g.add_argument("--chunks", default=DEFAULT_CHUNKS)
    g.add_argument("--out", default=None, help="default runs/<provider>_<mode>.jsonl")
    g.add_argument("--k", type=int, default=5, help="chunks retrieved (rag)")
    g.add_argument("--prompt", default=None,
                   help="system prompt file for rag mode, e.g. prompts/rag_v2.txt (default: built-in baseline)")
    g.add_argument("--max-chars", type=int, default=2500, help="truncate each chunk in the prompt")
    g.add_argument("--sleep", type=float, default=0.0, help="pause between calls (Groq rate limits)")
    g.add_argument("--limit", type=int, default=0, help="only first N questions (smoke test)")
    g.add_argument("--json-mode", action="store_true", help="send response_format=json_object")
    g.add_argument("--no-think", action="store_true", help="qwen: disable thinking via chat_template_kwargs")
    g.add_argument("--think", action="store_true",
                   help="enable thinking (qwen: enable_thinking, glm: thinking on, groq: reasoning_effort=high); "
                        "writes runs/<provider>_<mode>_think.jsonl")
    g.add_argument("--temperature", type=float, default=0.0,
                   help="sampling temperature (Qwen recommends ~0.6 in thinking mode)")
    g.add_argument("--max-tokens", type=int, default=0, help="completion budget (default 8192 with --think)")
    g.add_argument("--overwrite", action="store_true", help="ignore existing results")
    g.add_argument("--force", action="store_true", help="run even if golden set has errors")
    g.add_argument("--sources", default="data/sources.csv", help="agent: table for resolve_chemical")
    g.add_argument("--max-tool-calls", type=int, default=6, help="agent: tool-call budget per question")
    g.add_argument("--guard", action="store_true", help="guardrails on: input filter, document sanitizer, output contract (guardrails.py)")
    g.add_argument("--timeout", type=int, default=0, help="seconds to wait for one model reply (default 120, 600 with --think)")

    s = sub.add_parser("score")
    s.add_argument("runs", nargs="+")
    s.add_argument("--judge", choices=PROVIDERS, default=None)
    s.add_argument("--metrics-out", default="runs/metrics.json")

    u = sub.add_parser("suite", help="baseline + Version A + Version B on one golden set, then score")
    u.add_argument("--providers", nargs="+", choices=[p for p in PROVIDERS if p != "judge"], required=True)
    u.add_argument("--golden", default=DEFAULT_GOLDEN)
    u.add_argument("--versions", nargs="+", choices=list(SUITE_VERSIONS), default=list(SUITE_VERSIONS))
    u.add_argument("--judge", choices=PROVIDERS, default=None)
    u.add_argument("--no-think", action="store_true", help="passed to generate (use for qwen)")
    u.add_argument("--limit", type=int, default=0)
    u.add_argument("--skip-generate", action="store_true", help="only score existing run files")
    u.add_argument("--metrics-out", default=None, help="default runs/metrics_suite<_goldenstem>.json")

    a = ap.parse_args(argv)
    if a.cmd == "suite":
        return cmd_suite(a, ap)
    if a.cmd == "generate":
        for label, path in (("golden", a.golden), ("chunks", a.chunks)):
            if not Path(path).exists():
                sys.exit(f"{label} file not found: {path}  (pass --{label} <path>)")
        cmd_generate(a)
    else:
        cmd_score(a)


if __name__ == "__main__":
    main()