"""Diagnose the NVIDIA endpoint (GLM generator and inkling judge). One attempt per test, no retries.

  python nvidia_check.py

Tells apart: network/VPN problem, bad key, model removed, model overloaded, and "model is thinking
too long" (the streaming test shows whether any token arrives).
"""
import json
import os
import time

import requests

import run_eval  # noqa: F401  (loads .env the same way the harness does)

BASE = os.environ.get("GLM_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
KEY = os.environ.get("GLM_API_KEY") or os.environ.get("NVIDIA_API_KEY")
GLM = os.environ.get("GLM_MODEL", "z-ai/glm-5.3-flash")
JUDGE = os.environ.get("JUDGE_MODEL", "")
H = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
MSG = [{"role": "user", "content": "Reply with the single word OK."}]


def test(name, fn):
    t0 = time.time()
    try:
        out = fn()
        print(f"[ OK ] {name:45} {time.time() - t0:5.1f}s  {out}")
    except Exception as e:
        print(f"[FAIL] {name:45} {time.time() - t0:5.1f}s  {type(e).__name__}: {str(e)[:160]}")


def post(model, extra=None, timeout=45):
    r = requests.post(f"{BASE}/chat/completions", headers=H, timeout=timeout,
                      json={"model": model, "messages": MSG, "max_tokens": 200, "temperature": 0, **(extra or {})})
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    m = r.json()["choices"][0]["message"]
    return repr((m.get("content") or "")[:40])


def stream(model, extra=None, timeout=45):
    t0, first, n = time.time(), None, 0
    with requests.post(f"{BASE}/chat/completions", headers=H, stream=True, timeout=(10, timeout),
                       json={"model": model, "messages": MSG, "max_tokens": 200, "stream": True, **(extra or {})}) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        for line in r.iter_lines():
            if line.startswith(b"data: ") and line != b"data: [DONE]":
                n += 1
                first = first or time.time() - t0
    return f"{n} chunks, first after {first:.1f}s" if first else "connected, but no tokens arrived"


print(f"endpoint {BASE}\nkey      {'set (' + KEY[:6] + '...)' if KEY else 'MISSING'}\n"
      f"proxy    {os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or 'none'}\n")
test("list models (network + key)", lambda: f"{len(requests.get(f'{BASE}/models', headers=H, timeout=20).json()['data'])} models")
test("is GLM model still listed", lambda: GLM in [m['id'] for m in requests.get(f'{BASE}/models', headers=H, timeout=20).json()['data']])
test(f"GLM {GLM} reasoning_effort=low", lambda: post(GLM, {"reasoning_effort": "low"}))
test(f"GLM {GLM} no reasoning parameter", lambda: post(GLM))
test(f"GLM streaming", lambda: stream(GLM, {"reasoning_effort": "low"}))
if JUDGE:
    test(f"judge {JUDGE}", lambda: post(JUDGE))