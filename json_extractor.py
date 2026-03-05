"""
Structured JSON extraction from news headlines using Ollama models.

Enforces output schema with Pydantic validation and implements retry logic:
1. Send headline → request JSON extraction
2. If JSON is invalid → retry once with a corrected/stricter prompt
3. If still invalid → record graceful failure

Tracks JSON validity rate per model across all test prompts.

Usage:
    python json_extractor.py                              # All models, all headlines
    python json_extractor.py --models llama3.2:3b         # Single model
    python json_extractor.py --num-prompts 5              # Quick test
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import httpx
import pandas as pd
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODELS = ["llama3.2:3b", "phi4-mini:3.8b", "mistral:7b"]
PROMPTS_DIR = Path(__file__).parent / "prompts"
RESULTS_DIR = Path(__file__).parent / "results"

# ---------------------------------------------------------------------------
# Pydantic schema for structured extraction
# ---------------------------------------------------------------------------


class HeadlineExtraction(BaseModel):
    """Schema for extracted information from a news headline."""

    entity: str = Field(..., description="The main entity (company, person, org)")
    sentiment: str = Field(
        ..., description="Sentiment: 'positive', 'negative', or 'neutral'"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0"
    )

    @field_validator("sentiment")
    @classmethod
    def validate_sentiment(cls, v: str) -> str:
        allowed = {"positive", "negative", "neutral"}
        v_lower = v.strip().lower()
        if v_lower not in allowed:
            raise ValueError(
                f"Sentiment must be one of {allowed}, got '{v}'"
            )
        return v_lower


# ---------------------------------------------------------------------------
# JSON extraction helpers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_INITIAL = (
    "You are a precise JSON extraction assistant. You MUST respond with ONLY "
    "a valid JSON object, no markdown, no explanation, no extra text. "
    "The JSON must have exactly these keys:\n"
    '- "entity": the main entity (company, person, or organization)\n'
    '- "sentiment": one of "positive", "negative", or "neutral"\n'
    '- "confidence": a float between 0.0 and 1.0\n\n'
    "Example output:\n"
    '{"entity": "Apple", "sentiment": "positive", "confidence": 0.85}'
)

SYSTEM_PROMPT_RETRY = (
    "Your previous response was not valid JSON. You MUST respond with ONLY "
    "a raw JSON object on a single line. No markdown code fences, no explanation. "
    "The JSON must have EXACTLY these three keys:\n"
    '  "entity" (string), "sentiment" (one of: "positive","negative","neutral"), '
    '"confidence" (float 0.0-1.0)\n\n'
    "Respond with NOTHING except the JSON object."
)


def extract_json_from_text(text: str) -> str | None:
    """Try to extract a JSON object from model output that may contain extra text."""
    text = text.strip()

    # Strip markdown code fences
    if "```" in text:
        match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()

    # Try to find a JSON object pattern
    match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if match:
        return match.group(0)

    return text if text.startswith("{") else None


def call_ollama(
    model: str,
    prompt: str,
    system: str,
    temperature: float = 0.0,
) -> tuple[str, float]:
    """Call Ollama and return (response_text, latency_ms)."""
    payload = {
        "model": model,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": temperature},
    }
    start = time.perf_counter()
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload)
        resp.raise_for_status()
    latency_ms = (time.perf_counter() - start) * 1000
    return resp.json().get("response", ""), latency_ms


def extract_headline(
    model: str, headline: str
) -> dict:
    """
    Extract structured data from a headline with retry logic.

    Returns dict with: entity, sentiment, confidence, valid, attempt, latency_ms, raw_response
    """
    user_prompt = (
        f"Extract the entity, sentiment, and confidence from this headline:\n\n"
        f'"{headline}"'
    )

    for attempt in range(1, 3):  # max 2 attempts
        system = SYSTEM_PROMPT_INITIAL if attempt == 1 else SYSTEM_PROMPT_RETRY
        raw_response, latency_ms = call_ollama(model, user_prompt, system)

        json_str = extract_json_from_text(raw_response)
        if json_str is None:
            continue

        try:
            parsed = json.loads(json_str)
            extraction = HeadlineExtraction(**parsed)
            return {
                "entity": extraction.entity,
                "sentiment": extraction.sentiment,
                "confidence": extraction.confidence,
                "valid": True,
                "attempt": attempt,
                "latency_ms": round(latency_ms, 2),
                "raw_response": raw_response[:300],
            }
        except (json.JSONDecodeError, ValueError, TypeError):
            if attempt == 1:
                continue  # retry
            # Second attempt also failed — graceful failure

    return {
        "entity": "",
        "sentiment": "",
        "confidence": 0.0,
        "valid": False,
        "attempt": 2,
        "latency_ms": round(latency_ms, 2),
        "raw_response": raw_response[:300] if raw_response else "",
    }


# ---------------------------------------------------------------------------
# Main extraction runner
# ---------------------------------------------------------------------------


def run_extraction(
    models: list[str],
    headlines: list[dict],
    num_prompts: int | None = None,
) -> pd.DataFrame:
    """Run JSON extraction across all models and headlines."""
    if num_prompts:
        headlines = headlines[:num_prompts]

    total = len(models) * len(headlines)
    results = []
    idx = 0

    for model in models:
        print(f"\n{'='*60}")
        print(f"  JSON Extraction: {model}")
        print(f"  Headlines: {len(headlines)}")
        print(f"{'='*60}")

        for headline_data in headlines:
            idx += 1
            hid = headline_data["id"]
            headline = headline_data["headline"]

            print(f"  [{idx}/{total}] #{hid}: {headline[:50]}...", end="", flush=True)

            try:
                result = extract_headline(model, headline)
                status = "✓" if result["valid"] else "✗"
                retry_note = " (retry)" if result["attempt"] > 1 else ""
                print(
                    f" {status}{retry_note}  {result.get('entity', '?')} | "
                    f"{result.get('sentiment', '?')} | "
                    f"conf={result.get('confidence', 0)}"
                )
                results.append(
                    {
                        "model": model,
                        "headline_id": hid,
                        "headline": headline,
                        **result,
                    }
                )
            except Exception as exc:
                print(f" ✗  Error: {exc}")
                results.append(
                    {
                        "model": model,
                        "headline_id": hid,
                        "headline": headline,
                        "entity": "",
                        "sentiment": "",
                        "confidence": 0.0,
                        "valid": False,
                        "attempt": 0,
                        "latency_ms": 0,
                        "raw_response": str(exc),
                    }
                )

    return pd.DataFrame(results)


def print_validity_summary(df: pd.DataFrame) -> None:
    """Print JSON validity rate per model."""
    print(f"\n{'='*60}")
    print("  JSON VALIDITY SUMMARY")
    print(f"{'='*60}\n")

    for model in df["model"].unique():
        model_df = df[df["model"] == model]
        total = len(model_df)
        valid = model_df["valid"].sum()
        retries = (model_df["attempt"] == 2).sum()
        first_try = ((model_df["attempt"] == 1) & model_df["valid"]).sum()

        print(f"  {model}:")
        print(f"    Valid:        {valid}/{total} ({valid/total*100:.1f}%)")
        print(f"    First-try:    {first_try}/{total} ({first_try/total*100:.1f}%)")
        print(f"    Needed retry: {retries}")
        print(f"    Failed:       {total - valid}")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="JSON extraction from news headlines with Pydantic validation"
    )
    parser.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS, help="Models to test"
    )
    parser.add_argument(
        "--num-prompts", type=int, default=None, help="Limit number of headlines"
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  📋 JSON Extraction Benchmark")
    print("=" * 60)

    # Check Ollama
    try:
        httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
    except Exception:
        print("\n  ❌ Ollama is not running! Start it with: ollama serve")
        sys.exit(1)

    # Load headlines
    headlines_file = PROMPTS_DIR / "news_headlines.json"
    with open(headlines_file, "r", encoding="utf-8") as f:
        headlines = json.load(f)

    # Run extraction
    df = run_extraction(args.models, headlines, args.num_prompts)

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "json_extraction_results.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"\n  💾 Results saved to: {csv_path}")

    # Print summary
    print_validity_summary(df)

    print(f"{'='*60}")
    print("  ✅ JSON extraction benchmark complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
