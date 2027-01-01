# LLM Drag Race ⚡

A single-page demo that races two LLM providers side-by-side with live streaming — **OpenAI GPT-4o-mini** vs **Groq Llama 3.3 70B** — both routed through **[agentgateway](https://agentgateway.dev)**, an open-source AI-native proxy.

Watch tokens stream in real time, compare Time to First Token (TTFT) and total completion time, and inspect gateway-level telemetry that proves every request flows through the proxy.

#### Screenshots

https://github.com/user-attachments/assets/f3e2bade-7335-4e62-8b02-e8a7e4900a08

<img width="2984" height="3252" alt="screencapture-localhost-8000-2026-07-02-17_07_39" src="https://github.com/user-attachments/assets/329f8f53-2ff3-4e16-a804-1726eb31539d" />
<img width="2984" height="6730" alt="screencapture-localhost-8000-2026-07-02-17_07_54" src="https://github.com/user-attachments/assets/f49a9863-209a-4e82-8314-a2ce82c891bf" />
<img width="2984" height="2726" alt="screencapture-localhost-8000-2026-07-02-17_08_06" src="https://github.com/user-attachments/assets/40919575-14d9-4a19-8ba3-eddfdb643666" />
<img width="2984" height="6896" alt="screencapture-localhost-8000-2026-07-02-17_08_23" src="https://github.com/user-attachments/assets/9ed813e9-f2be-4647-a098-0e86f221dbed" />
<img width="2984" height="2500" alt="screencapture-localhost-8000-2026-07-02-17_07_16" src="https://github.com/user-attachments/assets/43eed643-171a-49fb-826f-3b54968b4390" />
<img width="2984" height="6596" alt="screencapture-localhost-8000-2026-07-02-17_07_27" src="https://github.com/user-attachments/assets/eba51bb9-12a5-4957-a9e1-f68c4db55942" />

---

## What it demonstrates

| Feature | How it shows up |
|---|---|
| Streaming vs non-streaming | Toggle per provider — see "wall of text" vs live token-by-token output |
| TTFT measurement | Captured client-side (ms from request → first token) and by the gateway independently |
| Gateway observability | Live panel pulls Prometheus metrics from agentgateway's `/metrics` endpoint |
| Multi-provider routing | One gateway port, two backends — routed by model name in the request body |
| Concurrent LLM calls | Both providers race simultaneously via `asyncio.gather` |

---

## Architecture

```
Browser (index.html)
      │
      │  POST /race  (SSE stream)
      ▼
FastAPI backend (main.py, port 8000)
      │
      │  ChatOpenAI → http://localhost:4000/v1
      │  (model=gpt-4o-mini  OR  model=llama-3.3-70b-versatile)
      ▼
agentgateway (port 4000)            ← admin/metrics on port 15000/15020
      │                  │
      ▼                  ▼
OpenAI API           Groq API
(gpt-4o-mini)   (llama-3.3-70b-versatile)
```

**Key design choices:**

- Both LLM calls run **concurrently** — they push events into a shared `asyncio.Queue`; a single consumer yields SSE lines to the browser.
- agentgateway routes by **model name** in the JSON body, not by URL prefix. One endpoint handles both providers.
- The frontend accumulates raw markdown in a string and re-renders via `marked.js` on every token — partial markdown resolves naturally as tokens arrive.
- The gateway telemetry panel fetches `http://localhost:15020/metrics` (Prometheus format) through the FastAPI `/gateway-stats` endpoint, parses it server-side, and returns structured JSON.

---

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11+, FastAPI, uvicorn |
| Streaming | FastAPI `StreamingResponse` + Server-Sent Events |
| LLM framework | LangChain (`langchain-openai`) |
| HTTP client | `httpx` (async, for fetching gateway metrics) |
| Gateway | [agentgateway](https://agentgateway.dev) v1.3+ |
| Frontend | Vanilla JS, inline CSS — zero build step |
| Markdown | [marked.js](https://marked.js.org/) via CDN |

---

## Project structure

```
llm-drag-race/
├── agentgateway.yaml   # Gateway config — two LLM backends, port 4000
├── main.py             # FastAPI: /race SSE endpoint + /gateway-stats
├── index.html          # Single-file frontend
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Setup & run

### 1. Install agentgateway

```bash
curl -sL https://agentgateway.dev/install | bash
```

### 2. Clone and install Python deps

```bash
git clone https://github.com/harishkotra/llm-drag-race
cd llm-drag-race
pip install -r requirements.txt
```

### 3. Configure API keys

```bash
cp .env.example .env
# Edit .env and add your keys:
# OPENAI_API_KEY=sk-...
# GROQ_API_KEY=gsk_...
```

### 4. Start agentgateway

```bash
set -a && source .env && set +a
agentgateway -f agentgateway.yaml
```

### 5. Start the backend

```bash
python main.py
```

### 6. Open the app

Navigate to **http://localhost:8000**

---

## How it works — code walkthrough

### Concurrent streaming (main.py)

Both LLM calls are launched concurrently. Events from each are pushed into a shared queue so a single SSE stream carries both:

```python
async def run_agent(agent, llm, prompt, do_stream, queue, start):
    if do_stream:
        first = True
        async for chunk in llm.astream([HumanMessage(content=prompt)]):
            if not chunk.content:
                continue
            if first:
                ttft_ms = round((time.perf_counter() - start) * 1000)
                await queue.put({"agent": agent, "type": "ttft", "ms": ttft_ms})
                first = False
            await queue.put({"agent": agent, "type": "token", "content": chunk.content})
        ...

@app.post("/race")
async def race(req: RaceRequest):
    queue = asyncio.Queue()
    start = time.perf_counter()

    async def stream_events():
        tasks = [
            asyncio.create_task(run_agent("openai", openai_llm, ...)),
            asyncio.create_task(run_agent("groq", groq_llm, ...)),
        ]
        done_count = 0
        while done_count < 2:
            event = await queue.get()
            if event.get("type") in ("done", "error"):
                done_count += 1
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(stream_events(), media_type="text/event-stream")
```

### agentgateway config (agentgateway.yaml)

```yaml
llm:
  models:
  - name: gpt-4o-mini
    provider: openai
    params:
      apiKey: "$OPENAI_API_KEY"
  - name: llama-3.3-70b-versatile
    provider: groq
    params:
      apiKey: "$GROQ_API_KEY"
```

Both models are served from `http://localhost:4000/v1/chat/completions`. The gateway routes by the `model` field in the request body.

### Gateway metrics (main.py)

```python
@app.get("/gateway-stats")
async def gateway_stats():
    async with httpx.AsyncClient(timeout=3.0) as client:
        resp = await client.get("http://localhost:15020/metrics")
        raw = parse_prometheus(resp.text)
        return JSONResponse(extract_stats(raw))
```

The Prometheus scrape exposes metrics like:

```
agentgateway_gen_ai_server_time_to_first_token_sum{gen_ai_system="groq",...} 0.745
agentgateway_gen_ai_client_token_usage_sum{gen_ai_token_type="output",gen_ai_system="openai",...} 2239.0
```

### Markdown rendering (index.html)

Tokens are accumulated in a raw string and re-rendered on each token event:

```js
function appendToken(agent, content) {
  rawText[agent] += content;
  const out = document.getElementById(`output${cap(agent)}`);
  out.innerHTML = marked.parse(rawText[agent]) + '<span class="cursor"></span>';
  out.scrollTop = out.scrollHeight;
}
```

---

## Contributing

Pull requests are welcome. To run in dev mode:

```bash
uvicorn main:app --reload --port 8000
```

### Ideas for new features

- **Add more providers** — Anthropic, Mistral, Bedrock, Gemini. Each is a new entry in `agentgateway.yaml` and a new panel in the frontend.
- **Historical race log** — store race results in SQLite, show a leaderboard of which provider wins most often.
- **Cost calculator** — use token counts from the gateway metrics + provider pricing to show $/race.
- **Prompt library** — built-in prompts categorized by type (coding, creative, reasoning) for repeatable benchmarks.
- **agentgateway rate limiting** — add `localRateLimit` to the YAML and build a UI that shows rate limit headers in the SSE stream.
- **Multi-turn conversations** — extend the `/race` endpoint to accept message history and race multi-turn chat.
- **Export results** — download race results as JSON or CSV for offline analysis.
- **WebSocket mode** — replace SSE with a WebSocket for bi-directional control (pause/cancel mid-stream).

## License

MITNC-1.1: MIT-style terms plus a No Capture clause.

Use, copy, modify, merge, publish, distribute and sell this freely, commercial use included.

It is not OSI open source. A lab that trains on public knowledge and then restricts public
research, or VIP-gates frontier models to a hand-picked few, is excluded from the license
until that conduct has been cured publicly for 30 consecutive days.

See [LICENSE](LICENSE) for the full text.
