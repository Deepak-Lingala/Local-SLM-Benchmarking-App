"""
Temperature determinism experiment for local SLM models.

Compares model output consistency at temperature=0.0 vs temperature=0.7:
- At temp=0.0: run each prompt once (should be deterministic)
- At temp=0.7: run each prompt 5 times, measure output variance
- Uses difflib.SequenceMatcher for string similarity measurement

Reports per-prompt and per-model variance statistics.

Usage:
    python temperature_study.py                             # All models
    python temperature_study.py --models llama3.2:3b        # Single model
    python temperature_study.py --num-prompts 5             # Quick test
    python temperature_study.py --runs 3                    # Fewer runs per prompt
"""

import argparse
import json
import sys
import time
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import httpx
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODELS = ["llama3.2:3b", "phi4-mini:3.8b", "mistral:7b"]
PROMPTS_DIR = Path(__file__).parent / "prompts"
RESULTS_DIR = Path(__file__).parent / "results"

TEMPERATURES = [0.0, 0.7]
DEFAULT_RUNS_PER_PROMPT = 5  # number of runs at temp=0.7 for variance measurement


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def call_ollama(model: str, prompt: str, temperature: float) -> tuple[str, float]:
    """Call Ollama and return (response_text, latency_ms)."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 256,
        },
    }
    start = time.perf_counter()
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload)
        resp.raise_for_status()
    latency_ms = (time.perf_counter() - start) * 1000
    return resp.json().get("response", ""), latency_ms


def compute_pairwise_similarity(responses: list[str]) -> float:
    """
    Compute average pairwise similarity across all response pairs
    using difflib.SequenceMatcher.

    Returns a value between 0.0 (completely different) and 1.0 (identical).
    """
    if len(responses) < 2:
        return 1.0

    similarities = []
    for a, b in combinations(responses, 2):
        ratio = SequenceMatcher(None, a, b).ratio()
        similarities.append(ratio)

    return sum(similarities) / len(similarities) if similarities else 1.0


def compute_variance_pct(similarity: float) -> float:
    """Convert similarity ratio to variance percentage."""
    return round((1.0 - similarity) * 100, 1)


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------


def run_temperature_experiment(
    models: list[str],
    prompts: list[dict],
    num_prompts: int | None = None,
    runs_per_prompt: int = DEFAULT_RUNS_PER_PROMPT,
) -> pd.DataFrame:
    """
    Run the temperature experiment:
    - temp=0.0: 1 run per prompt (deterministic baseline)
    - temp=0.7: N runs per prompt (measure variance)
    """
    if num_prompts:
        prompts = prompts[:num_prompts]

    results = []

    for model in models:
        print(f"\n{'='*60}")
        print(f"  Temperature Study: {model}")
        print(f"  Prompts: {len(prompts)} | Runs at temp=0.7: {runs_per_prompt}")
        print(f"{'='*60}")

        for prompt_data in prompts:
            pid = prompt_data["id"]
            prompt_text = prompt_data["prompt"]
            category = prompt_data.get("category", "general")

            print(f"\n  Prompt #{pid} ({category}): {prompt_text[:50]}...")

            # --- Temperature 0.0 (deterministic) ---
            print(f"    temp=0.0: ", end="", flush=True)
            resp_0, latency_0 = call_ollama(model, prompt_text, 0.0)
            print(f"✓ ({latency_0:.0f}ms)")

            # --- Temperature 0.7 (multiple runs) ---
            responses_07 = []
            latencies_07 = []
            for run in range(1, runs_per_prompt + 1):
                print(f"    temp=0.7 run {run}/{runs_per_prompt}: ", end="", flush=True)
                resp, latency = call_ollama(model, prompt_text, 0.7)
                responses_07.append(resp)
                latencies_07.append(latency)
                print(f"✓ ({latency:.0f}ms)")

            # Compute similarity and variance
            similarity_07 = compute_pairwise_similarity(responses_07)
            variance_pct = compute_variance_pct(similarity_07)

            # Also check: how similar is temp=0.0 output to temp=0.7 outputs?
            cross_similarities = [
                SequenceMatcher(None, resp_0, r).ratio() for r in responses_07
            ]
            avg_cross_similarity = (
                sum(cross_similarities) / len(cross_similarities)
                if cross_similarities
                else 1.0
            )

            print(
                f"    → Variance at 0.7: {variance_pct}% | "
                f"Similarity within 0.7 runs: {similarity_07:.3f} | "
                f"Cross-temp similarity: {avg_cross_similarity:.3f}"
            )

            results.append(
                {
                    "model": model,
                    "prompt_id": pid,
                    "category": category,
                    "prompt": prompt_text[:100],
                    "response_temp_0": resp_0[:200],
                    "latency_temp_0_ms": round(latency_0, 2),
                    "num_runs_temp_07": runs_per_prompt,
                    "similarity_within_07": round(similarity_07, 4),
                    "variance_pct_07": variance_pct,
                    "avg_cross_temp_similarity": round(avg_cross_similarity, 4),
                    "avg_latency_temp_07_ms": round(
                        sum(latencies_07) / len(latencies_07), 2
                    ),
                    "responses_temp_07_preview": " ||| ".join(
                        r[:100] for r in responses_07
                    ),
                }
            )

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Summary and reporting
# ---------------------------------------------------------------------------


def print_summary(df: pd.DataFrame) -> None:
    """Print a formatted summary of the temperature study."""
    print(f"\n{'='*70}")
    print("  TEMPERATURE STUDY SUMMARY")
    print(f"{'='*70}")

    for model in df["model"].unique():
        model_df = df[df["model"] == model]
        avg_variance = model_df["variance_pct_07"].mean()
        max_variance = model_df["variance_pct_07"].max()
        min_variance = model_df["variance_pct_07"].min()
        avg_similarity = model_df["similarity_within_07"].mean()
        avg_cross = model_df["avg_cross_temp_similarity"].mean()

        print(f"\n  {model}:")
        print(f"    At temp=0.7, output varied {avg_variance:.1f}% on average across {df['num_runs_temp_07'].iloc[0]} runs")
        print(f"    Variance range: {min_variance:.1f}% — {max_variance:.1f}%")
        print(f"    Avg within-temp-0.7 similarity: {avg_similarity:.3f}")
        print(f"    Avg cross-temperature similarity: {avg_cross:.3f}")

    # Per-category breakdown
    if len(df["category"].unique()) > 1:
        print(f"\n  Per-Category Variance (temp=0.7):")
        cat_summary = (
            df.groupby(["model", "category"])["variance_pct_07"]
            .mean()
            .round(1)
            .unstack()
        )
        print(f"\n{cat_summary.to_string()}")

    print()


def generate_temperature_report_section(df: pd.DataFrame) -> str:
    """Generate a markdown section for inclusion in the benchmark report."""
    lines = [
        "## Temperature Determinism Study",
        "",
        "Comparing model output consistency at temperature=0.0 vs temperature=0.7.",
        "",
        "| Model | Avg Variance (%) | Min Variance (%) | Max Variance (%) | Cross-Temp Similarity |",
        "|-------|-------------------|-------------------|-------------------|----------------------|",
    ]

    for model in df["model"].unique():
        model_df = df[df["model"] == model]
        avg_var = model_df["variance_pct_07"].mean()
        min_var = model_df["variance_pct_07"].min()
        max_var = model_df["variance_pct_07"].max()
        cross_sim = model_df["avg_cross_temp_similarity"].mean()
        lines.append(
            f"| {model} | {avg_var:.1f} | {min_var:.1f} | {max_var:.1f} | {cross_sim:.3f} |"
        )

    runs = df["num_runs_temp_07"].iloc[0]
    lines.extend(
        [
            "",
            f"*Each prompt was run {runs} times at temp=0.7 to measure variance.*",
            "",
        ]
    )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Temperature determinism experiment for local SLMs"
    )
    parser.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS, help="Models to test"
    )
    parser.add_argument(
        "--num-prompts", type=int, default=None, help="Limit number of prompts"
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS_PER_PROMPT,
        help=f"Runs per prompt at temp=0.7 (default: {DEFAULT_RUNS_PER_PROMPT})",
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  🌡️  Temperature Determinism Study")
    print("=" * 60)

    # Check Ollama
    try:
        httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
    except Exception:
        print("\n  ❌ Ollama is not running! Start it with: ollama serve")
        sys.exit(1)

    # Load prompts
    prompts_file = PROMPTS_DIR / "temperature_prompts.json"
    with open(prompts_file, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    # Run experiment
    df = run_temperature_experiment(
        models=args.models,
        prompts=prompts,
        num_prompts=args.num_prompts,
        runs_per_prompt=args.runs,
    )

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "temperature_study_results.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"\n  💾 Results saved to: {csv_path}")

    # Save report section
    report_section = generate_temperature_report_section(df)
    report_path = RESULTS_DIR / "temperature_study_section.md"
    report_path.write_text(report_section, encoding="utf-8")
    print(f"  📄 Report section saved to: {report_path}")

    # Print summary
    print_summary(df)

    print(f"{'='*60}")
    print("  ✅ Temperature study complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
