#!/usr/bin/env python3
"""Reproduce Gemma 4 tool-calling problems on the AssemblyAI LLM Gateway, and the prompt fix.

Standard library only. Needs ASSEMBLYAI_API_KEY (and OPENROUTER_API_KEY for --target openrouter).

  python3 repro.py single --tries 40                      # one request, text-first rule: tool call leaks into content
  python3 repro.py convo --rules none --convos 6          # full calls, agent prompt as-is
  python3 repro.py convo --rules fix --convos 6           # same, with the fix rules appended
  python3 repro.py convo --script questions --rules fix   # questions-only caller: crm must stay quiet

Every request is written to results/<run>.jsonl with its X-Request-Id.
"""

import argparse
import http.client
import json
import os
import re
import ssl
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

TARGETS = {
    "assemblyai": {
        "host": "llm-gateway.assemblyai.com",
        "path": "/v1/chat/completions",
        "key_env": "ASSEMBLYAI_API_KEY",
        "model": "assemblyai-gemma-4-31b",
        "extra": {"stream_options": {"include_usage": True}},
    },
    "openrouter": {
        "host": "openrouter.ai",
        "path": "/api/v1/chat/completions",
        "key_env": "OPENROUTER_API_KEY",
        "model": "anthropic/claude-haiku-5.5",
        "extra": {"usage": {"include": True}},
    },
}

# Canned results so a conversation can continue after a tool call.
TOOL_RESULTS = {
    "check_availability": {
        "slots": [
            {"slot_id": "slot_tue_1000", "start": "Tuesday 10:00 AM"},
            {"slot_id": "slot_tue_1400", "start": "Tuesday 2:00 PM"},
            {"slot_id": "slot_wed_1100", "start": "Wednesday 11:00 AM"},
        ]
    },
}

LEAK = re.compile(r"<\s*/?\s*(tool_call|tool_code|call:|function)|<\|", re.I)
SAVE_CLAIM = re.compile(r"\b(noted|saved|recorded|logged|i have your (contact )?details|got your details|on file)\b", re.I)


def stream(target, model, messages, tools):
    """One streaming chat completion. Retries 429s, honoring Retry-After."""
    t = TARGETS[target]
    body = json.dumps({
        "model": model or t["model"], "messages": messages, "temperature": 1.0, "max_tokens": 1000,
        "stream": True, "tools": tools, **t["extra"],
    }).encode()
    key = os.environ.get(t["key_env"]) or exit(f"Set {t['key_env']} first.")
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    for attempt in range(8):
        conn = http.client.HTTPSConnection(t["host"], context=ssl.create_default_context(), timeout=60)
        t0 = time.perf_counter()
        conn.request("POST", t["path"], body=body, headers=headers)
        resp = conn.getresponse()
        request_id = resp.getheader("X-Request-Id") or resp.getheader("x-generation-id")
        if resp.status == 429:
            resp.read()
            retry_after = resp.getheader("Retry-After") or ""
            time.sleep(min(30.0, float(retry_after) if retry_after.isdigit() else 2.0 ** attempt))
            continue
        if resp.status != 200:
            return {"status": resp.status, "error": resp.read()[:500].decode(errors="replace"), "request_id": request_id}
        text, calls, finish, ttft = [], {}, None, None
        for line in resp:  # read the SSE stream as it arrives, so ttft_s is the real time to first token
            raw = line.decode().strip()
            if not raw.startswith("data:") or raw[5:].strip() in ("", "[DONE]"):
                continue
            for ch in json.loads(raw[5:]).get("choices") or []:
                d = ch.get("delta") or {}
                if (d.get("content") or d.get("tool_calls")) and ttft is None:
                    ttft = time.perf_counter() - t0
                text.append(d.get("content") or "")
                for tc in d.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
        return {"status": 200, "request_id": request_id, "text": "".join(text),
                "tool_calls": [calls[k] for k in sorted(calls)], "finish_reason": finish, "ttft_s": ttft,
                "total_s": time.perf_counter() - t0}
    return {"status": 429, "error": "rate limited after retries", "request_id": request_id}


def system_prompt(rules):
    prompt = (DATA / "system_prompt.txt").read_text().rstrip()
    if rules != "none":
        prompt += "\n\n" + (DATA / f"rules_{rules.replace('-', '_')}.txt").read_text().strip()
    now = datetime.now(timezone.utc).astimezone()
    return prompt + "\n\nCurrent date and time: " + now.strftime("%A, %B %d, %Y %I:%M %p %Z")


def run_conversation(args, script, tools, system, convo, out, lock):
    history = [{"role": "system", "content": system}, {"role": "assistant", "content": script["opening"]}]
    for turn, line in enumerate(script["caller_lines"]):
        history.append({"role": "user", "content": line})
        for leg in range(3):  # a turn may take a tool round trip before the spoken reply
            r = stream(args.target, args.model, history, tools)
            r.update(convo=convo, turn=turn, leg=leg, caller=line)
            with lock:
                out.write(json.dumps(r) + "\n")
                out.flush()
            if r["status"] != 200:
                history.append({"role": "assistant", "content": "Sorry, could you say that again?"})
                break
            if not r["tool_calls"]:
                history.append({"role": "assistant", "content": r["text"] or "Okay."})
                break
            calls = []
            for i, tc in enumerate(r["tool_calls"]):
                tc["id"] = tc["id"] or f"call_{convo}_{turn}_{leg}_{i}"
                calls.append({"id": tc["id"], "type": "function",
                              "function": {"name": tc["name"], "arguments": tc["arguments"] or "{}"}})
            history.append({"role": "assistant", "content": r["text"] or None, "tool_calls": calls})
            for tc in r["tool_calls"]:
                history.append({"role": "tool", "tool_call_id": tc["id"],
                                "content": json.dumps(TOOL_RESULTS.get(tc["name"], {"ok": True}))})
            if any(tc["name"] == "end_call" for tc in r["tool_calls"]):
                return


def scorecard(path, script_name):
    turns = {}
    for raw in open(path):
        r = json.loads(raw)
        turns.setdefault((r["convo"], r["turn"]), []).append(r)
    n_convos = len({c for c, _ in turns})
    last = len(json.load(open(DATA / f"script_{script_name}.json"))["caller_lines"]) - 1
    s = dict(requests=0, errors=0, leaks=0, save_claim_without_crm=0, crm_turns=[], avail_turns=[], end_call=0)
    leak_ids = []
    for (convo, turn), legs in sorted(turns.items()):
        names = [tc["name"] for r in legs for tc in r.get("tool_calls", [])]
        text = " ".join(r.get("text", "") for r in legs)
        s["requests"] += len(legs)
        s["errors"] += sum(r["status"] != 200 for r in legs)
        for r in legs:
            if LEAK.search(r.get("text", "")):
                s["leaks"] += 1
                leak_ids.append(r.get("request_id"))
        if SAVE_CLAIM.search(text) and "crm" not in names:
            s["save_claim_without_crm"] += 1
        if "crm" in names:
            s["crm_turns"].append(turn)
        if "check_availability" in names:
            s["avail_turns"].append(turn)
        if turn == last and "end_call" in names:
            s["end_call"] += 1
    print(f"\n{path.name}: {n_convos} conversations, {s['requests']} requests, {s['errors']} errors")
    print(f"  tool call leaked into text          {s['leaks']}   {leak_ids[:5]}")
    print(f"  said 'noted/saved' without crm      {s['save_claim_without_crm']}")
    print(f"  turns with crm (by caller line #)   {len(s['crm_turns'])}  {sorted(set(s['crm_turns']))}")
    print(f"  turns with check_availability       {len(s['avail_turns'])}  {sorted(set(s['avail_turns']))}")
    print(f"  goodbye ended with end_call         {s['end_call']}/{n_convos}")


def cmd_convo(args):
    script = json.load(open(DATA / f"script_{args.script}.json"))
    tools = json.load(open(DATA / "tools.json"))
    system = system_prompt(args.rules)
    (HERE / "results").mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = HERE / "results" / f"{stamp}-{args.target}-{args.script}-rules_{args.rules}.jsonl"
    lock = threading.Lock()
    with open(path, "w") as out:
        pending = list(range(args.convos))
        while pending:
            batch, pending = pending[: args.parallel], pending[args.parallel :]
            threads = [threading.Thread(target=run_conversation, args=(args, script, tools, system, c, out, lock)) for c in batch]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
    scorecard(path, args.script)


def cmd_single(args):
    """First caller turn only, with the instruction to write text before the tool call."""
    script = json.load(open(DATA / "script_lead.json"))
    tools = json.load(open(DATA / "tools.json"))
    messages = [{"role": "system", "content": system_prompt(args.rules)},
                {"role": "assistant", "content": script["opening"]},
                {"role": "user", "content": script["caller_lines"][0]}]
    leaks = 0
    for i in range(args.tries):
        r = stream(args.target, args.model, messages, tools)
        leaked = bool(LEAK.search(r.get("text", "")))
        leaks += leaked
        tools_seen = [tc["name"] for tc in r.get("tool_calls", [])]
        print(f"{i:2d} {r['status']} {'LEAK' if leaked else 'ok  '} tool_calls={tools_seen} "
              f"finish={r.get('finish_reason')} request_id={r.get('request_id')}\n     text={r.get('text', r.get('error', ''))!r}")
    print(f"\n{leaks}/{args.tries} responses returned the tool call inside delta.content")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("single", "convo"):
        p = sub.add_parser(name)
        p.add_argument("--target", choices=sorted(TARGETS), default="assemblyai")
        p.add_argument("--model", help="override the model id")
        if name == "single":
            p.add_argument("--tries", type=int, default=20)
            p.add_argument("--rules", choices=["text-first", "fix", "none"], default="text-first")
        else:
            p.add_argument("--rules", choices=["none", "fix", "text-first"], default="none")
            p.add_argument("--script", choices=["lead", "questions"], default="lead")
            p.add_argument("--convos", type=int, default=8)
            p.add_argument("--parallel", type=int, default=2, help="conversations at once (mind the rate limit)")
    args = ap.parse_args()
    {"single": cmd_single, "convo": cmd_convo}[args.cmd](args)


if __name__ == "__main__":
    main()
