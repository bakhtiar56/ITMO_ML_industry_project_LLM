"""Offline tests for the Version B agent: no API calls, a scripted fake LLM plays the model.

Run from the project root:  python -m pytest tests -q     (or: python tests/test_agent.py)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import os  # noqa: E402
os.chdir(ROOT)

from agent import first_json_object, run_agent  # noqa: E402
from sds_tools import SDSTools, check_args, TOOL_SPECS  # noqa: E402

TOOLS = SDSTools()
PROMPT = (ROOT / "prompts" / "agent_v1.txt").read_text(encoding="utf-8")


def fake_llm(replies):
    """Returns an llm(messages) that plays the given replies in order and records what it saw."""
    seen = []

    def llm(messages):
        seen.append([dict(m) for m in messages])
        content = replies[len(seen) - 1] if len(seen) <= len(replies) else replies[-1]
        return {"content": content, "reasoning": "", "latency_s": 0.01,
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                "finish_reason": "stop"}
    llm.seen = seen
    return llm


def call(tool, **args):
    return json.dumps({"tool": tool, "args": args})


def final(refused, answer, cites):
    return json.dumps({"final": {"refused": refused, "answer": answer, "citations": cites}})


# ---------------------------------------------------------------- tools
def test_resolve_synonyms_from_sds_and_common_names():
    doc = lambda n: [m["doc"] for m in TOOLS.resolve_chemical(n)["matches"]]
    assert doc("caustic soda") == ["sodium_hydroxide_fisher"]          # SDS Section 1 synonym
    assert doc("muriatic acid") == ["hydrochloric_acid_fisher"]
    assert doc("bleach") == ["sodium_hypochlorite_fisher"]             # manual common name
    assert set(doc("lye")) == {"sodium_hydroxide_fisher", "potassium_hydroxide_fisher"}  # ambiguous
    assert doc("7664-93-9") == ["sulfuric_acid_fisher"]                # CAS
    assert doc("sulfric acid") == ["sulfuric_acid_fisher"]             # typo
    assert doc("37% hydrochloric acid") == ["hydrochloric_acid_fisher"]
    assert doc("benzene") == [] and doc("acids") == []                 # not in corpus / a class


def test_search_routes_to_section():
    r = TOOLS.search_sds("acetone_fisher", "flash point", section=9)
    assert r["ok"] and r["results"] and all(x["section"] == 9 for x in r["results"])
    assert TOOLS.search_sds("acetone_fisher.pdf", "flash point")["ok"]  # .pdf accepted


def test_tool_contract_errors_are_returned_not_raised():
    assert not TOOLS.call("search_sds", {"doc": "acetone", "query": "x y"})["ok"]           # unknown doc
    assert "between" in TOOLS.call("search_sds", {"doc": "acetone_fisher", "query": "pH", "section": 17})["error"]
    assert "unknown argument" in TOOLS.call("resolve_chemical", {"name": "acetone", "x": 1})["error"]
    assert "missing" in TOOLS.call("search_sds", {"doc": "acetone_fisher"})["error"]
    assert "unknown tool" in TOOLS.call("delete_sds", {})["error"]
    spec = next(s for s in TOOL_SPECS if s["name"] == "search_sds")
    assert check_args(spec, {"doc": "a", "query": "ok", "section": True}) is not None      # bool is not int


# ---------------------------------------------------------------- loop
def test_happy_path_records_trace_cost_and_retrieved():
    llm = fake_llm([call("resolve_chemical", name="acetone"),
                    call("search_sds", doc="acetone_fisher", query="flash point", section=9),
                    final(False, "-20 °C / -4 °F", ["acetone_fisher_s09_p05"])])
    r = run_agent("What's the flash point of acetone?", TOOLS, llm, PROMPT)
    assert r["stop_reason"] == "final" and r["schema_ok"] and not r["refused"]
    assert r["n_tool_calls"] == 2 and r["n_llm_calls"] == 3
    assert r["usage"]["total_tokens"] == 330
    assert "acetone_fisher_s09_p05" in [x["id"] for x in r["retrieved"]]
    assert "{TOOLS}" not in llm.seen[0][0]["content"] and "resolve_chemical" in llm.seen[0][0]["content"]


def test_only_first_json_object_is_executed():
    # model writes a call AND a made-up result AND a final answer in one reply
    sneaky = (call("search_sds", doc="acetone_fisher", query="flash point", section=9)
              + '\nResult of search_sds: {"ok": true, "results": [{"id": "fake_s01_p01"}]}\n'
              + final(False, "made up", ["fake_s01_p01"]))
    llm = fake_llm([sneaky, final(False, "-20 °C", ["acetone_fisher_s09_p05"])])
    r = run_agent("flash point of acetone?", TOOLS, llm, PROMPT)
    assert r["n_tool_calls"] == 1 and r["answer"] == "-20 °C"
    history = llm.seen[1]
    assert "fake_s01_p01" not in history[2]["content"]     # stored assistant turn = executed call only


def test_format_errors_get_feedback_then_give_up():
    r = run_agent("q", TOOLS, fake_llm(["not json", final(True, "Not in SDS.", [])]), PROMPT)
    assert r["stop_reason"] == "final" and r["refused"]
    r = run_agent("q", TOOLS, fake_llm(["no", "still no", "nope", "never"]), PROMPT)
    assert r["stop_reason"] == "format_errors" and r["refused"] and not r["parse_ok"]


def test_budget_is_enforced():
    loop = call("search_sds", doc="acetone_fisher", query="flash point")
    r = run_agent("q", TOOLS, fake_llm([loop] * 20), PROMPT, max_tool_calls=3)
    assert r["n_tool_calls"] == 3 and r["stop_reason"] == "budget" and r["refused"]


def test_hallucinated_citation_fails_schema():
    llm = fake_llm([call("search_sds", doc="acetone_fisher", query="flash point", section=9),
                    final(False, "-20 °C", ["acetone_fisher_s08_p04"])])     # never returned
    r = run_agent("q", TOOLS, llm, PROMPT)
    assert not r["schema_ok"] and any("not returned" in p for p in r["schema_problems"])


def test_refusal_without_tools_and_lenient_keys():
    r = run_agent("price of acetone?", TOOLS, fake_llm([final(True, "Prices are not in an SDS.", [])]), PROMPT)
    assert r["refused"] and r["schema_ok"] and r["n_tool_calls"] == 0
    llm = fake_llm(['```json\n{"name": "resolve_chemical", "arguments": "{\\"name\\": \\"lye\\"}"}\n```',
                    '<think>hmm</think>{"refused": true, "answer": "x", "citations": []}'])
    r = run_agent("q", TOOLS, llm, PROMPT)
    assert r["n_tool_calls"] == 1 and r["steps"][0]["result"]["matches"] and r["refused"]


def test_first_json_object():
    assert first_json_object('blah {"a": {"b": 1}} {"c": 2}') == {"a": {"b": 1}}
    assert first_json_object("{broken {\"ok\": 1}") == {"ok": 1}
    assert first_json_object("none") is None


def native(tool, **args):
    return {"content": "", "tool_calls": [{"type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]}


def fake_llm_raw(replies):
    """Like fake_llm, but each reply is a dict merged into the response (for native tool calls)."""
    seen = []

    def llm(messages):
        seen.append(messages)
        r = replies[min(len(seen), len(replies)) - 1]
        base = {"content": "", "reasoning": "", "latency_s": 0.01, "usage": {}, "finish_reason": "stop", "tool_calls": None}
        return {**base, **(r if isinstance(r, dict) else {"content": r})}
    return llm


def test_native_tool_calls_groq_style():
    llm = fake_llm_raw([native("resolve_chemical", name="acetone"),
                        native("search_sds", doc="acetone_fisher", query="flash point", section=9),
                        final(False, "-20 C", ["acetone_fisher_s09_p05"])])
    r = run_agent("flash point of acetone?", TOOLS, llm, PROMPT)
    assert r["stop_reason"] == "final" and r["schema_ok"] and r["n_tool_calls"] == 2
    assert all(s["native_call"] for s in r["steps"][:2])


def test_native_final_called_as_tool_and_rejected_call():
    llm = fake_llm_raw([{"content": "", "provider_error": "HTTP 400: tool call validation failed: unknown tool lookup"},
                        native("final", refused=True, answer="Not in the SDS.", citations=[])])
    r = run_agent("q", TOOLS, llm, PROMPT)
    assert r["refused"] and r["stop_reason"] == "final"
    assert "rejected your tool call" in r["steps"][0]["error"]


def test_answer_recovered_from_rejected_call():
    # Groq rejected a call to a made-up tool "json" but returned the model's text in failed_generation
    recovered = {"content": final(True, "Prices are not in an SDS.", []),
                 "provider_error": "HTTP 400: tool call validation failed: attempted to call tool 'json'"}
    r = run_agent("price of acetone?", TOOLS, fake_llm_raw([recovered]), PROMPT)
    assert r["stop_reason"] == "final" and r["refused"] and r["schema_ok"]
    assert "provider_error" in r["steps"][0]


def test_openai_tools_include_final():
    from sds_tools import openai_tools
    names = [t["function"]["name"] for t in openai_tools()]
    assert names == ["resolve_chemical", "search_sds", "final"]


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("ok  ", name)
            except Exception as e:
                fails += 1; print("FAIL", name, repr(e))
    sys.exit(1 if fails else 0)
