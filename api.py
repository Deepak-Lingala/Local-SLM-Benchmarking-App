"""
FastAPI wrapper for Ollama local model inference.

Provides a REST API for generating text from locally-served models via Ollama,
with detailed performance metrics including time-to-first-token, tokens/sec,
and total latency.
"""

import time
import json
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL = "http://localhost:11434"
SUPPORTED_MODELS = ["llama3.2:3b", "phi4-mini:3.8b", "mistral:7b"]

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Local LLM Benchmark Suite",
    description="FastAPI wrapper for benchmarking local SLMs via Ollama",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class GenerateRequest(BaseModel):
    model: str = Field(..., description="Ollama model name, e.g. 'llama3.2:3b'")
    prompt: str = Field(..., description="The prompt to send to the model")
    temperature: float = Field(
        default=0.7, ge=0.0, le=2.0, description="Sampling temperature"
    )
    system: Optional[str] = Field(
        default=None, description="Optional system prompt"
    )
    max_tokens: Optional[int] = Field(
        default=None, description="Maximum tokens to generate"
    )


class GenerateResponse(BaseModel):
    response: str = Field(..., description="Generated text")
    tokens_generated: int = Field(..., description="Number of tokens generated")
    time_to_first_token_ms: float = Field(
        ..., description="Time to first token in milliseconds"
    )
    total_latency_ms: float = Field(
        ..., description="Total generation latency in milliseconds"
    )
    tokens_per_second: float = Field(..., description="Tokens generated per second")
    model: str = Field(..., description="Model used for generation")


class HealthResponse(BaseModel):
    status: str
    ollama_connected: bool
    available_models: list[str]
    supported_models: list[str]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check Ollama connectivity and list available models."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            available = [m["name"] for m in data.get("models", [])]
        return HealthResponse(
            status="healthy",
            ollama_connected=True,
            available_models=available,
            supported_models=SUPPORTED_MODELS,
        )
    except Exception as exc:
        return HealthResponse(
            status=f"unhealthy — {exc}",
            ollama_connected=False,
            available_models=[],
            supported_models=SUPPORTED_MODELS,
        )


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    """
    Generate text from a local Ollama model with performance metrics.

    Streams the response from Ollama to measure time-to-first-token
    accurately, then aggregates the full response.
    """
    # Build the Ollama request payload
    payload: dict = {
        "model": req.model,
        "prompt": req.prompt,
        "stream": True,
        "options": {"temperature": req.temperature},
    }
    if req.system:
        payload["system"] = req.system
    if req.max_tokens is not None:
        payload["options"]["num_predict"] = req.max_tokens

    response_text = ""
    tokens_generated = 0
    time_to_first_token_ms: Optional[float] = None

    start = time.perf_counter()

    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            async with client.stream(
                "POST", f"{OLLAMA_BASE_URL}/api/generate", json=payload
            ) as stream:
                async for line in stream.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)

                    # Capture time-to-first-token on the first chunk
                    if time_to_first_token_ms is None and chunk.get("response"):
                        time_to_first_token_ms = (
                            (time.perf_counter() - start) * 1000
                        )

                    response_text += chunk.get("response", "")

                    # Count tokens from the final chunk's metadata
                    if chunk.get("done", False):
                        eval_count = chunk.get("eval_count")
                        if eval_count is not None:
                            tokens_generated = eval_count
                        break

    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama. Is it running on localhost:11434?",
        )
    except httpx.ReadTimeout:
        raise HTTPException(
            status_code=504,
            detail="Ollama request timed out after 300 seconds.",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    end = time.perf_counter()
    total_latency_ms = (end - start) * 1000

    # Fallback: estimate tokens if Ollama didn't report eval_count
    if tokens_generated == 0 and response_text:
        tokens_generated = max(1, len(response_text.split()) * 4 // 3)

    if time_to_first_token_ms is None:
        time_to_first_token_ms = total_latency_ms

    tokens_per_second = (
        (tokens_generated / (total_latency_ms / 1000)) if total_latency_ms > 0 else 0.0
    )

    return GenerateResponse(
        response=response_text,
        tokens_generated=tokens_generated,
        time_to_first_token_ms=round(time_to_first_token_ms, 2),
        total_latency_ms=round(total_latency_ms, 2),
        tokens_per_second=round(tokens_per_second, 2),
        model=req.model,
    )


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
