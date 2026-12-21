# Gemma 4 31B on the AssemblyAI LLM Gateway: tool calls returned as text, and a prompt fix

A small repro for the AssemblyAI technical team. We want to use `assemblyai-gemma-4-31b` as the live LLM of a voice agent (it is about 3x faster than what we run today), and found two tool-calling problems:

1. **Tool calls come back as plain text in `delta.content`.** When the model writes reply text before a tool call, about 1 in 10 responses carries the call inside the content (for example `<tool_code>crm(...)</tool_code>` or `call:crm{notes:<|"|>…<|"|>}`), with no `tool_calls` and `finish_reason: "stop"`. In a voice agent that text is spoken to the caller.
2. **Weak tool-use adherence.** With the agent prompt as written, Gemma never called the `crm` tool, where other models we tested call it on every turn that carries a detail.

A prompt addition (`data/rules_fix.txt`) fixes both for us: tool calls are returned alone, with no text before them. **We'd like you to confirm whether (1) is a server-side tool-parser issue, and whether a fix is planned**, so we can drop the workaround.

## Run it

Python 3.10+, standard library only.

```bash
export ASSEMBLYAI_API_KEY=...

# 1. One request, 40 tries: the prompt asks for reply text first, then the tool call
python3 repro.py single --tries 40

# 2. Full conversations (10 caller lines, tools answered with canned results)
python3 repro.py convo --rules none --convos 6         # agent prompt as-is
python3 repro.py convo --rules fix --convos 6          # with the fix appended
python3 repro.py convo --script questions --rules fix  # caller only asks questions: crm should stay quiet

# Optional comparison model
export OPENROUTER_API_KEY=...
python3 repro.py convo --target openrouter --rules none --convos 6
```

Each run writes every request, with its `X-Request-Id`, to `results/*.jsonl` and prints a scorecard. `--parallel` defaults to 2 conversations at once to stay under the rate limit; 429s are retried using `Retry-After`.

All requests use `model: assemblyai-gemma-4-31b`, `stream: true`, `temperature: 1.0`, `max_tokens: 1000`, `stream_options.include_usage`, and the 7 tool definitions in `data/tools.json`, against `https://llm-gateway.assemblyai.com/v1/chat/completions` (US).

## What's in here

| Path | What it is |
|---|---|
| `repro.py` | The repro and scorer |
| `data/system_prompt.txt` | The agent's system prompt (a fictional real estate agency used for testing) |
| `data/tools.json` | Tool definitions as sent (`crm`, `check_availability`, `book_appointment`, `end_call`, ...) |
| `data/script_lead.json`, `data/script_questions.json` | Caller lines for the two test calls |
| `data/rules_text_first.txt` | An instruction that asks for reply text before the tool call; this provokes issue 1 |
| `data/rules_fix.txt` | The fix we ship for Gemma agents |
| `evidence/` | Our run outputs (below) |

## Results (2026-12-21, US gateway)

### 1. Tool call returned as text

`python3 repro.py single --tries 40` (`rules_text_first`): **4 of 40 responses** returned the call in `delta.content`, with no `tool_calls` (`evidence/single_text_first.txt`). Another probe the same morning: 1 of 10 (raw stream saved).

| X-Request-Id | Content returned (truncated) |
|---|---|
| `d42faa32-39fc-40e9-9a88-63de4a1990e1` | `... What is your budget? <tool_code>crm(notes="Purpose: rent, Property Type: apartment, ...")</tool_code>` (full SSE: `evidence/leak_d42faa32-...sse`) |
| `af1c9a01-80b2-44dc-bd1a-6222b98d77d1` | `... budget for the rental? <tool_code>\n{\n  "crm": {\n    "notes": "Purpose: Rent, ..."` |
| `b5d829db-1f89-4d6e-9b2a-02893e361799` | `... budget for the apartment? <tool_call:crm{notes:<\|"\|>Purpose: Rent, ...<\|"\|>,stage:<\|"\|>Qualifying<\|"\|>,...}>` |
| `fa52f946-02ea-48af-b764-25f6b4f12e93` | `... budget for the rental?call:crm{notes:<\|"\|>Purpose: Rent, ...<\|"\|>}` |
| `df35c5c2-a472-4402-84c1-cc064d54fbbc` | `... What is your budget? <tool_code>crm(notes='Purpose: Rent, ...')` |

The saved stream ends with `finish_reason: "stop"`, `stop_reason: 106` and `system_fingerprint: "vllm-0.32.0-6006df14"`; every chunk of the call is in `delta.content`.

Our guess, for you to confirm or correct: `fa52f946` looks like Gemma's native tool-call body (`call:crm{...<|"|>...}`) streamed as content with its start token dropped, which would fit a tool parser that only recognises a call at the start of the generation, not after text. The other formats (`<tool_code>`, `<tool_call:...>`) look like the model imitating a call in text once it has started writing prose.

When text came first, other responses did parse correctly (the call arrived in `tool_calls` after the text), so this is intermittent. In multi-turn runs the rate varied between 0 of 101 requests (`evidence/runs/*text-first.jsonl`, today) and 16 of about 120 (yesterday, same prompt; that run also added a short "already said" note to the system prompt on the request after a tool result).

### 2. Tool-use adherence, and the fix

| Lead call, 6 conversations each | Prompt as-is | With `rules_fix.txt` |
|---|---|---|
| Turns where `crm` was called (caller gives details on lines 0-4) | **0** | **30** (lines 0-4 every time) |
| `check_availability` on "this week?" / "next Tuesday?" | 7 | 12 |
| Goodbye ended with `end_call` | 6/6 | 6/6 |
| Tool call leaked into text | 0 | 0 |

On the questions-only call with the fix (4 conversations), `crm` fired only on the one line that carries a detail ("I am looking to rent a two bedroom apartment"), `check_availability` on "Can I come and see one this week?", and every goodbye ended with `end_call`.

For reference, in our internal benchmark (same agent prompt and tools), Claude Haiku 5.5 via OpenRouter with the prompt as-is called `crm` on 23-32 of the matching turns. In that benchmark, with the fix, Gemma's time to the first speakable sentence was p50 0.79 s against 2.25 s for Haiku, measured from our servers in AWS us-east-1 and including the tool round trip. `repro.py` records `ttft_s` and `total_s` per request, but these latency figures come from the internal benchmark, not from the run files here.

Run files: `evidence/runs/` (these record only `total_s`, the full response time).

## The fix

`data/rules_fix.txt`, appended to the system prompt of agents whose model is a Gemma model:

```text
Tool rules (always apply):
- When you use a tool, return only the tool call, with no reply text in that response. You speak after the tool result comes back. Never write a tool call, tag or code in your reply text.
- If you have a crm tool: whenever the caller's message gives a detail your instructions ask you to collect (...), first call crm with every new detail written in notes, then reply after its result. Do this on every such message, not only the first one.
- Never say "I've noted", "I have your details" or similar. (...)
- If you have check_availability: when the caller asks to see something, asks for an appointment or asks about open times, call it right away. (...)
- When the caller says goodbye, write your goodbye as reply text and call end_call in that same response.
```

The cost: a turn that saves a detail now takes two requests (tool call, then reply) instead of one.

## Questions for AssemblyAI

1. Is the tool call in `delta.content` (issue 1) a known issue with the Gemma 4 tool parser on this deployment? Is a fix planned, and can text followed by a tool call in the same response be supported?
2. Is there a recommended `tool_choice` or chat-template setting for Gemma 4 that improves tool-use adherence?
3. Is `assemblyai-gemma-4-31b` the speculative-decoding deployment from your [Gemma 4 blog post](https://www.assemblyai.com/blog/assemblyai-gemma-4-31b), and is it separate from the Bedrock `gemma-4-31b` in the models list?

## License

MIT
