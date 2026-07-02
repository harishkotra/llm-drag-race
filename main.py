import asyncio
import json
import os
import re
import time
from pathlib import Path

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

load_dotenv()

app = FastAPI()

GATEWAY = "http://localhost:4000/v1"
METRICS_URL = "http://localhost:15020/metrics"

# Direct provider URLs (bypasses agentgateway)
OPENAI_DIRECT = "https://api.openai.com/v1"
GROQ_DIRECT = "https://api.groq.com/openai/v1"


def parse_prometheus(text: str) -> dict:
    """Extract gen_ai metrics from Prometheus exposition format into structured dict."""
    result = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r'^(\w+)\{([^}]*)\}\s+([\d.e+\-]+)', line)
        if not m:
            continue
        metric_name, labels_str, value = m.group(1), m.group(2), float(m.group(3))
        if not metric_name.startswith("agentgateway_gen_ai"):
            continue
        labels = dict(re.findall(r'(\w+)="([^"]*)"', labels_str))
        system = labels.get("gen_ai_system", "")
        token_type = labels.get("gen_ai_token_type", "")
        key = (metric_name, system, token_type)
        result[key] = result.get(key, 0) + value
    return result


def extract_stats(raw: dict) -> dict:
    def get(metric, system, token_type=""):
        return raw.get((metric, system, token_type), 0)

    stats = {}
    for system, label in [("openai", "openai"), ("groq", "groq")]:
        req_count = get("agentgateway_gen_ai_client_token_usage_count", system, "input")
        input_tokens = get("agentgateway_gen_ai_client_token_usage_sum", system, "input")
        output_tokens = get("agentgateway_gen_ai_client_token_usage_sum", system, "output")
        ttft_sum = get("agentgateway_gen_ai_server_time_to_first_token_sum", system)
        ttft_count = get("agentgateway_gen_ai_server_time_to_first_token_count", system)
        tpot_sum = get("agentgateway_gen_ai_server_time_per_output_token_sum", system)
        tpot_count = get("agentgateway_gen_ai_server_time_per_output_token_count", system)
        dur_sum = get("agentgateway_gen_ai_server_request_duration_sum", system)
        dur_count = get("agentgateway_gen_ai_server_request_duration_count", system)

        stats[label] = {
            "requests": int(req_count),
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "avg_ttft_ms": round(ttft_sum / ttft_count * 1000) if ttft_count else None,
            "avg_tpot_ms": round(tpot_sum / tpot_count * 1000, 2) if tpot_count else None,
            "avg_duration_s": round(dur_sum / dur_count, 2) if dur_count else None,
        }
    return stats


class RaceRequest(BaseModel):
    prompt: str
    stream_openai: bool = True
    stream_groq: bool = True
    use_gateway: bool = True


@app.get("/")
async def index():
    return FileResponse(Path(__file__).parent / "index.html")


async def run_agent(
    agent: str,
    llm: ChatOpenAI,
    prompt: str,
    do_stream: bool,
    queue: asyncio.Queue,
    start: float,
):
    try:
        if do_stream:
            first = True
            total_tokens = 0
            async for chunk in llm.astream([HumanMessage(content=prompt)]):
                content = chunk.content
                if not content:
                    continue
                if first:
                    ttft_ms = round((time.perf_counter() - start) * 1000)
                    await queue.put({"agent": agent, "type": "ttft", "ms": ttft_ms})
                    first = False
                total_tokens += 1
                await queue.put({"agent": agent, "type": "token", "content": content})
            total_ms = round((time.perf_counter() - start) * 1000)
            await queue.put({"agent": agent, "type": "done", "total_ms": total_ms, "total_tokens": total_tokens})
        else:
            response = await llm.ainvoke([HumanMessage(content=prompt)])
            total_ms = round((time.perf_counter() - start) * 1000)
            content = response.content
            total_tokens = len(content.split())
            await queue.put({"agent": agent, "type": "token", "content": content})
            await queue.put({"agent": agent, "type": "done", "total_ms": total_ms, "total_tokens": total_tokens})
    except Exception as e:
        await queue.put({"type": "error", "agent": agent, "message": str(e)})


@app.post("/race")
async def race(req: RaceRequest):
    openai_base = GATEWAY if req.use_gateway else OPENAI_DIRECT
    groq_base = GATEWAY if req.use_gateway else GROQ_DIRECT

    openai_llm = ChatOpenAI(
        model="gpt-4o-mini",
        base_url=openai_base,
        api_key=os.getenv("OPENAI_API_KEY", "placeholder"),
        streaming=req.stream_openai,
    )
    groq_llm = ChatOpenAI(
        model="llama-3.3-70b-versatile",
        base_url=groq_base,
        api_key=os.getenv("GROQ_API_KEY", "placeholder"),
        streaming=req.stream_groq,
    )

    queue: asyncio.Queue = asyncio.Queue()
    start = time.perf_counter()

    async def stream_events():
        tasks = [
            asyncio.create_task(run_agent("openai", openai_llm, req.prompt, req.stream_openai, queue, start)),
            asyncio.create_task(run_agent("groq", groq_llm, req.prompt, req.stream_groq, queue, start)),
        ]

        done_count = 0
        while done_count < 2:
            event = await queue.get()
            if event.get("type") in ("done", "error"):
                done_count += 1
            yield f"data: {json.dumps(event)}\n\n"

        for t in tasks:
            t.cancel()

    return StreamingResponse(stream_events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/gateway-stats")
async def gateway_stats():
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(METRICS_URL)
            raw = parse_prometheus(resp.text)
            return JSONResponse(extract_stats(raw))
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=502)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
