"""Version B: a bounded tool-using agent over the SDS collection.

Protocol (provider-independent, so Groq, Qwen and GLM run the exact same loop): every model reply
must contain one JSON object, either
    {"tool": "<name>", "args": {...}}                                  -> we run the tool, send the result back
    {"final": {"refused": bool, "answer": str, "citations": [ids]}}   -> done
We use JSON in the message text rather than native function calling because the Qwen (vLLM) and
NVIDIA-hosted GLM endpoints are not guaranteed to have tool calling enabled; one protocol keeps
the comparison between models fair.

Autonomy and why it is safe:
  * tools are read-only (they read sources.csv and chunks.jsonl) -> no action needs human approval;
  * at most MAX_TOOL_CALLS tool calls and MAX_LLM_CALLS model calls per question;
  * only the FIRST JSON object of a reply is executed, so a model cannot write fake tool results;
  * tool arguments are validated against the contracts in sds_tools.TOOL_SPECS;
  * the final answer is schema-checked and its citations are checked against the chunk ids the
    tools actually returned (recorded, not silently fixed: the scorer reports it).
"""
import json
import re
import time

from sds_tools import tools_prompt_block

MAX_TOOL_CALLS = 6
MAX_LLM_CALLS = 9          # tool calls + room for a final answer and two format corrections
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_decoder = json.JSONDecoder()


def first_json_object(text):
    """Return the first complete JSON object in text (after removing <think> and code fences)."""
    t = THINK_RE.sub("", text or "")
    t = re.sub(r"```(?:json)?", "", t)
    for m in re.finditer(r"\{", t):
        try:
            obj, _ = _decoder.raw_decode(t[m.start():])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def native_call_to_obj(tool_calls):
    """First native tool call (OpenAI format) -> our action object. Used for models that call tools
    natively (gpt-oss on Groq); the contracts, validation and budget are the same as for JSON calls."""
    fn = (tool_calls[0] or {}).get("function") or {}
    args = fn.get("arguments") or "{}"
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"_unparsed": args}
    name = fn.get("name", "")
    if name == "final":                                   # model "called" the answer as a tool
        return {"final": args}
    return {"tool": name, "args": args}


def read_action(obj):
    """Map a reply object to ('tool', name, args) | ('final', payload) | ('invalid', why)."""
    if obj is None:
        return ("invalid", "no JSON object found")
    if isinstance(obj.get("final"), dict):
        return ("final", obj["final"])
    if "refused" in obj and "answer" in obj:              # bare final object: accept, it is unambiguous
        return ("final", obj)
    name = obj.get("tool") or obj.get("name")
    if isinstance(name, str):
        args = obj.get("args", obj.get("arguments", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return ("invalid", "args must be a JSON object")
        return ("tool", name, args if args is not None else {})
    return ("invalid", 'expected {"tool": ..., "args": {...}} or {"final": {...}}')


def check_final(f, seen_ids):
    """Schema check of the final answer. Returns (refused, answer, citations, schema_ok, problems)."""
    problems = []
    refused, answer, cites = f.get("refused"), f.get("answer"), f.get("citations", [])
    if not isinstance(refused, bool):
        problems.append("refused is not a boolean")
        refused = str(refused).lower() == "true"
    if not isinstance(answer, str) or not answer.strip():
        problems.append("answer is empty or not a string")
        answer = "" if answer is None else str(answer)
    if isinstance(cites, str):
        cites = [cites]
    if not isinstance(cites, list) or not all(isinstance(c, str) for c in cites):
        problems.append("citations is not a list of strings")
        cites = [str(c) for c in cites] if isinstance(cites, list) else []
    unknown = [c for c in cites if c not in seen_ids]
    if unknown:
        problems.append(f"citations not returned by any tool: {unknown}")
    if not refused and not cites:
        problems.append("answer has no citations")
    return refused, answer.strip(), cites, not problems, problems


def summarize_result(name, res):
    """What goes into the trace (full tool output is in the conversation, not stored twice)."""
    if not res.get("ok"):
        return {"ok": False, "error": res.get("error")}
    if name == "resolve_chemical":
        return {"ok": True, "matches": [m["doc"] for m in res["matches"]]}
    return {"ok": True, "ids": [x["id"] for x in res.get("results", [])], "note": res.get("note")}


def run_agent(question, tools, llm, system_template, max_tool_calls=MAX_TOOL_CALLS):
    """llm(messages) -> dict(content, reasoning, usage, latency_s, finish_reason), i.e. run_eval.chat.
    Returns a record fragment: answer fields + trace + retrieved chunks + summed cost."""
    system = system_template.replace("{TOOLS}", tools_prompt_block()).replace("{MAX_TOOL_CALLS}", str(max_tool_calls))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": f"Question: {question}"}]
    steps, retrieved, seen, cache = [], [], set(), {}
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    llm_latency = tool_latency = 0.0
    reasoning, n_tool, n_bad, final, stop, last = [], 0, 0, None, None, ""
    t_start = time.time()

    for n_llm in range(1, MAX_LLM_CALLS + 1):
        resp = llm(messages)
        last = resp["content"]
        llm_latency += resp["latency_s"]
        for k in usage:
            usage[k] += (resp.get("usage") or {}).get(k) or 0
        if resp.get("reasoning"):
            reasoning.append(resp["reasoning"])
        step = {"n": n_llm, "latency_s": resp["latency_s"], "usage": resp.get("usage"),
                "finish_reason": resp.get("finish_reason")}
        native = bool(resp.get("tool_calls"))
        obj = native_call_to_obj(resp["tool_calls"]) if native else first_json_object(resp["content"])
        act = read_action(obj)
        step["native_call"] = native
        if resp.get("provider_error"):
            step["provider_error"] = resp["provider_error"][:300]   # kept in the trace even if recovered

        if act[0] == "final":
            final = act[1]
            step["action"] = "final"
            steps.append(step)
            stop = "final"
            break

        if resp.get("provider_error"):
            if act[0] == "invalid":
                act = ("invalid", f"the API rejected your tool call ({resp['provider_error'][:200]}). "
                                  "Call only the declared tools; to give your answer, call the tool named final")
        if act[0] == "invalid":
            n_bad += 1
            step.update(action="invalid", error=act[1], content=resp["content"][:500])
            steps.append(step)
            if n_bad > 2:
                stop = "format_errors"
                break
            messages += [{"role": "assistant", "content": resp["content"]},
                         {"role": "user", "content": f"Format error: {act[1]}. Reply with exactly one JSON object: "
                                                     '{"tool": ..., "args": {...}} or {"final": {...}}.'}]
            continue

        _, name, args = act
        if n_tool >= max_tool_calls:
            step.update(action="tool_refused_budget", tool=name, args=args)
            steps.append(step)
            if stop == "budget_warned":
                stop = "budget"
                break
            stop = "budget_warned"
            messages += [{"role": "assistant", "content": json.dumps(obj)},
                         {"role": "user", "content": "Tool budget used up. Reply now with the final JSON object."}]
            continue

        n_tool += 1
        key = json.dumps([name, args], sort_keys=True)
        t0 = time.time()
        res = cache.get(key) or tools.call(name, args)
        dt = time.time() - t0
        tool_latency += dt
        if key in cache:
            res = {**res, "note": "duplicate call: same result as before"}
        cache[key] = res
        if name == "search_sds" and res.get("ok"):
            for x in res["results"]:
                if x["id"] not in seen:
                    seen.add(x["id"])
                    retrieved.append({"id": x["id"], "doc": res["doc"] + ".pdf", "section": x["section"],
                                      "page": x["page"], "score": x["score"], "step": n_llm})
        step.update(action="tool", tool=name, args=args, result=summarize_result(name, res),
                    tool_latency_s=round(dt, 4))
        steps.append(step)
        # history keeps only the object we executed: anything the model wrote after it is dropped
        messages += [{"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)},
                     {"role": "user", "content": f"Result of {name}:\n{json.dumps(res, ensure_ascii=False)}"
                                                 + (f"\n({max_tool_calls - n_tool} tool calls left)")}]
    else:
        stop = stop or "max_llm_calls"

    if final is not None:
        refused, answer, cites, schema_ok, problems = check_final(final, seen)
        parse_ok = True
    else:
        refused, answer, cites, schema_ok = True, f"Agent stopped without an answer ({stop}).", [], False
        problems, parse_ok = [f"no final answer: {stop}"], False

    return {
        "raw": last, "reasoning": "\n---\n".join(reasoning), "refused": refused, "answer": answer,
        "citations": cites, "parse_ok": parse_ok, "schema_ok": schema_ok, "schema_problems": problems,
        "stop_reason": stop, "n_llm_calls": len(steps), "n_tool_calls": n_tool,
        "latency_s": round(time.time() - t_start, 3), "llm_latency_s": round(llm_latency, 3),
        "tool_latency_s": round(tool_latency, 4), "usage": usage,
        "finish_reason": steps[-1].get("finish_reason") if steps else None,
        "retrieved": retrieved, "steps": steps,
    }
