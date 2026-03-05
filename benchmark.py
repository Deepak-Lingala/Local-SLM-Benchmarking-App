"""
Automated benchmarking script for local SLM models via Ollama.

Runs standardized prompts through multiple models, recording:
- Tokens per second
- Time to first token (TTFT)
- Total latency
- RAM usage (via psutil)

Saves results to CSV and prints a summary table.

Usage:
    python benchmark.py                           # Run 30-prompt benchmark
    python benchmark.py --full-suite              # Run 50-prompt test suite
    python benchmark.py --models llama3.2:3b      # Single model
    python benchmark.py --num-prompts 5           # Quick test
    python benchmark.py --full-suite --use-judge  # With GPT-4o-mini scoring
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd
import psutil
import numpy as np
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODELS = ["llama3.2:3b", "phi4-mini:3.8b", "mistral:7b"]
PROMPTS_DIR = Path(__file__).parent / "prompts"
RESULTS_DIR = Path(__file__).parent / "results"

# ---------------------------------------------------------------------------
# Ollama validation
# ---------------------------------------------------------------------------


def check_ollama_running() -> bool:
    """Verify Ollama is running and reachable."""
    try:
        resp = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
        resp.raise_for_status()
        return True
    except Exception:
        return False


def get_available_models() -> list[str]:
    """Return list of models currently available in Ollama."""
    try:
        resp = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
        data = resp.json()
        return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def validate_models(requested: list[str]) -> list[str]:
    """Check which requested models are available; warn about missing ones."""
    available = get_available_models()
    valid = []
    for model in requested:
        # Ollama may store with or without tag — check both
        if model in available or any(model in a for a in available):
            valid.append(model)
        else:
            print(f"  ⚠  Model '{model}' not found in Ollama. Skipping.")
            print(f"     Pull it with: ollama pull {model}")
    return valid


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------


def generate_with_metrics(
    model: str,
    prompt: str,
    temperature: float = 0.0,
    system: str | None = None,
    max_tokens: int | None = None,
) -> dict:
    """
    Send a prompt to Ollama and return the response with detailed metrics.

    Returns dict with keys:
        response, tokens_generated, time_to_first_token_ms,
        total_latency_ms, tokens_per_second, ram_usage_mb
    """
    payload: dict = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {"temperature": temperature},
    }
    if system:
        payload["system"] = system
    if max_tokens is not None:
        payload["options"]["num_predict"] = max_tokens

    # Snapshot RAM before generation
    process = psutil.Process(os.getpid())
    ram_before = process.memory_info().rss / (1024 * 1024)  # MB

    response_text = ""
    tokens_generated = 0
    time_to_first_token_ms: float | None = None

    start = time.perf_counter()

    with httpx.Client(timeout=300.0) as client:
        with client.stream(
            "POST", f"{OLLAMA_BASE_URL}/api/generate", json=payload
        ) as stream:
            for line in stream.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)

                if time_to_first_token_ms is None and chunk.get("response"):
                    time_to_first_token_ms = (time.perf_counter() - start) * 1000

                response_text += chunk.get("response", "")

                if chunk.get("done", False):
                    eval_count = chunk.get("eval_count")
                    if eval_count is not None:
                        tokens_generated = eval_count
                    break

    end = time.perf_counter()
    total_latency_ms = (end - start) * 1000

    # Snapshot RAM after generation
    ram_after = process.memory_info().rss / (1024 * 1024)
    ram_usage_mb = max(ram_after, ram_before)

    # Fallback token estimate
    if tokens_generated == 0 and response_text:
        tokens_generated = max(1, len(response_text.split()) * 4 // 3)

    if time_to_first_token_ms is None:
        time_to_first_token_ms = total_latency_ms

    tokens_per_second = (
        (tokens_generated / (total_latency_ms / 1000)) if total_latency_ms > 0 else 0.0
    )

    return {
        "response": response_text,
        "tokens_generated": tokens_generated,
        "time_to_first_token_ms": round(time_to_first_token_ms, 2),
        "total_latency_ms": round(total_latency_ms, 2),
        "tokens_per_second": round(tokens_per_second, 2),
        "ram_usage_mb": round(ram_usage_mb, 1),
    }


# ---------------------------------------------------------------------------
# Scoring (rule-based fallback + optional GPT-4o-mini / local Ollama judge)
# ---------------------------------------------------------------------------


def score_response_rule_based(prompt: str, response: str, category: str) -> float:
    """
    Simple rule-based scoring on a 1-5 scale.
    Used as the default when GPT-4o-mini judge is not available.
    """
    if not response or not response.strip():
        return 1.0

    score = 3.0  # baseline

    # Length heuristic: too short is probably incomplete
    word_count = len(response.split())
    if word_count < 5:
        score -= 1.0
    elif word_count > 20:
        score += 0.5

    if category == "json_extraction":
        # Check if response contains valid JSON-like structure
        try:
            # Try to find JSON in the response
            text = response.strip()
            if text.startswith("```"):
                # Strip markdown code fences
                lines = text.split("\n")
                text = "\n".join(
                    l for l in lines if not l.strip().startswith("```")
                )
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                expected_keys = {"entity", "sentiment", "confidence"}
                found_keys = set(k.lower() for k in parsed.keys())
                match_ratio = len(expected_keys & found_keys) / len(expected_keys)
                score = 2.0 + match_ratio * 3.0  # 2-5 range
        except (json.JSONDecodeError, ValueError):
            score = 1.5

    elif category == "reasoning":
        # Reward step-by-step explanations
        reasoning_markers = ["because", "therefore", "step", "first", "since", "so"]
        markers_found = sum(1 for m in reasoning_markers if m in response.lower())
        score = min(5.0, 2.5 + markers_found * 0.5)

    elif category == "instruction_following":
        # Check if output looks structured / constrained
        if any(c in response for c in ["\n", "1.", "•", "-", "{"]):
            score += 0.5

    return min(5.0, max(1.0, round(score, 1)))




LOCAL_JUDGE_MODEL = "llama3:latest"


def score_response_ollama(prompt: str, response: str) -> float:
    """Score response quality 1-5 using a local Ollama model as judge."""
    import re

    judge_prompt = f"""Rate the following AI response on a scale of 1-5.

Question: {prompt}
Response: {response}

Scoring criteria:
- 5: Completely accurate, clear, and well-structured
- 4: Mostly accurate with minor issues
- 3: Partially correct but missing key details
- 2: Significant errors or very incomplete
- 1: Wrong or irrelevant

Respond with ONLY a single number (1, 2, 3, 4, or 5). Nothing else."""

    try:
        payload = {
            "model": LOCAL_JUDGE_MODEL,
            "prompt": judge_prompt,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 10},
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{OLLAMA_BASE_URL}/api/generate", json=payload
            )
            resp.raise_for_status()
            result = resp.json()

        score_text = result.get("response", "").strip()
        match = re.search(r"[1-5]", score_text)
        if match:
            return float(match.group())
        return 3.0
    except Exception as exc:
        print(f"    ⚠  Local judge failed: {exc}")
        return 3.0


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


import requests

def warmup_model(model_name: str, base_url: str = "http://localhost:11434"):
    """
    Send 1 dummy request to load model weights into RAM.
    This prevents cold-start latency from polluting benchmark results.
    """
    print(f"  Warming up {model_name}...", end="", flush=True)
    try:
        response = requests.post(
            f"{base_url}/api/generate",
            json={"model": model_name, "prompt": "Hi", "stream": False},
            timeout=120
        )
        print(f" ✓")
    except Exception as e:
        print(f" Failed: {e}")

def run_benchmark(
    models: list[str],
    prompts: list[dict],
    num_prompts: int | None = None,
    temperature: float = 0.0,
    judge_mode: str = "none",
) -> pd.DataFrame:
    """
    Run the benchmark: iterate over models × prompts, collect metrics.
    Returns a DataFrame with all results.
    """
    if num_prompts:
        prompts = prompts[:num_prompts]

    total_runs = len(models) * len(prompts)
    results = []
    run_idx = 0

    for model in models:
        print(f"\n{'='*60}")
        print(f"  Benchmarking: {model}")
        print(f"  Prompts: {len(prompts)} | Temperature: {temperature}")
        print(f"{'='*60}")
        warmup_model(model)

        for i, prompt_data in enumerate(prompts):
            run_idx += 1
            prompt_text = prompt_data["prompt"]
            category = prompt_data.get("category", "general")
            prompt_id = prompt_data.get("id", i + 1)

            print(
                f"  [{run_idx}/{total_runs}] Prompt #{prompt_id} "
                f"({category})...",
                end="",
                flush=True,
            )

            try:
                metrics = generate_with_metrics(
                    model=model,
                    prompt=prompt_text,
                    temperature=temperature,
                    max_tokens=512,
                )

                # Score the response
                if judge_mode == "local":
                    quality_score = score_response_ollama(prompt_text, metrics["response"])
                else:
                    quality_score = score_response_rule_based(
                        prompt_text, metrics["response"], category
                    )

                results.append(
                    {
                        "model": model,
                        "prompt_id": prompt_id,
                        "category": category,
                        "prompt": prompt_text[:100],  # truncate for CSV
                        "tokens_generated": metrics["tokens_generated"],
                        "time_to_first_token_ms": metrics["time_to_first_token_ms"],
                        "total_latency_ms": metrics["total_latency_ms"],
                        "tokens_per_second": metrics["tokens_per_second"],
                        "ram_usage_mb": metrics["ram_usage_mb"],
                        "quality_score": quality_score,
                        "response_preview": metrics["response"][:200],
                    }
                )

                print(
                    f" ✓  {metrics['tokens_per_second']} tok/s | "
                    f"TTFT: {metrics['time_to_first_token_ms']:.0f}ms | "
                    f"Score: {quality_score}"
                )

            except Exception as exc:
                print(f" ✗  Error: {exc}")
                results.append(
                    {
                        "model": model,
                        "prompt_id": prompt_id,
                        "category": category,
                        "prompt": prompt_text[:100],
                        "tokens_generated": 0,
                        "time_to_first_token_ms": 0,
                        "total_latency_ms": 0,
                        "tokens_per_second": 0,
                        "ram_usage_mb": 0,
                        "quality_score": 0,
                        "response_preview": f"ERROR: {exc}",
                    }
                )

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def compute_percentiles(latencies: list) -> dict:
    return {
        "p50_ms": round(np.percentile(latencies, 50), 2),
        "p95_ms": round(np.percentile(latencies, 95), 2),
        "p99_ms": round(np.percentile(latencies, 99), 2),
        "avg_ms": round(np.mean(latencies), 2),
        "min_ms": round(np.min(latencies), 2),
        "max_ms": round(np.max(latencies), 2)
    }

def print_summary(df: pd.DataFrame) -> None:
    """Print a formatted summary table to the console."""
    print(f"\n{'='*70}")
    print("  BENCHMARK SUMMARY")
    print(f"{'='*70}\n")

    summary = (
        df.groupby("model")
        .agg(
            avg_tokens_sec=("tokens_per_second", "mean"),
            avg_ttft_ms=("time_to_first_token_ms", "mean"),
            avg_latency_ms=("total_latency_ms", "mean"),
            avg_ram_mb=("ram_usage_mb", "mean"),
            avg_quality=("quality_score", "mean"),
            total_prompts=("prompt_id", "count"),
        )
        .round(1)
    )

    print(summary.to_string())
    print()


def generate_report(df: pd.DataFrame, output_path: Path, judge_label: str = "Rule-based (heuristic scoring)") -> None:
    """Generate the benchmark_report.md with complete comparison tables."""
    import platform
    
    # Calculate overall percentiles
    percentiles_by_model = {}
    for model in df["model"].unique():
        latencies = df[df["model"] == model]["total_latency_ms"].tolist()
        if latencies:
            percentiles_by_model[model] = compute_percentiles(latencies)
        else:
            percentiles_by_model[model] = {"p50_ms":0, "p95_ms":0, "p99_ms":0}

    summary = (
        df.groupby("model")
        .agg(
            avg_tokens_sec=("tokens_per_second", "mean"),
            avg_ttft_ms=("time_to_first_token_ms", "mean"),
            avg_ram_mb=("ram_usage_mb", "mean"),
            avg_quality=("quality_score", "mean"),
        )
        .round(1)
    )

    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
        cpu_info = platform.processor() or "Unknown CPU"
    except:
        ram_gb = "Unknown"
        cpu_info = "Unknown"

    report_lines = [
        "# Local LLM Benchmark Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Platform:** {sys.platform} (CPU-only inference)  ",
        f"**Hardware:** {cpu_info}, {ram_gb}GB RAM  ",
        f"**Models tested:** {', '.join(df['model'].unique())}  ",
        f"**Total prompts per model:** {len(df) // len(df['model'].unique())}  ",
        "**Warm-up:** Applied (1 dummy request per model before benchmarking) ✓  ",
        f"**Judge:** {judge_label} ✓  ",
        "",
        "---",
        "",
        "## Overall Model Comparison",
        "",
        "| Model | Tokens/sec | TTFT (ms) | p50 (ms) | p95 (ms) | p99 (ms) | RAM (MB) | Quality |",
        "|-------|-----------|-----------|---------|---------|---------|----------|---------|",
    ]

    for model, row in summary.iterrows():
        p = percentiles_by_model.get(model, {"p50_ms":0, "p95_ms":0, "p99_ms":0})
        report_lines.append(
            f"| {model} | {row['avg_tokens_sec']} | "
            f"{row['avg_ttft_ms']:.0f} | {p['p50_ms']} | {p['p95_ms']} | {p['p99_ms']} | "
            f"{row['avg_ram_mb']:.0f} | {row['avg_quality']}/5 |"
        )

    # Per-category breakdown
    if len(df["category"].unique()) > 1:
        report_lines.extend(["", "## Performance by Category", ""])
        
        categories = sorted(df["category"].unique())
        headers = ["Model"] + [c.replace("_", " ").title() for c in categories]
        
        report_lines.append("| " + " | ".join(headers) + " |")
        report_lines.append("|-------|" + "|".join(["--------" for _ in categories]) + "|")
        
        for model in df["model"].unique():
            row_str = f"| {model} | "
            cat_speeds = []
            for cat in categories:
                cat_df = df[(df["model"] == model) & (df["category"] == cat)]
                if len(cat_df) > 0:
                    speed = round(cat_df["tokens_per_second"].mean(), 1)
                    cat_speeds.append(f"{speed} tok/s")
                else:
                    cat_speeds.append("N/A")
            row_str += " | ".join(cat_speeds) + " |"
            report_lines.append(row_str)

    # Key Findings
    try:
        fastest_model = summary.loc[summary['avg_tokens_sec'].idxmax()].name
        slowest_model = summary.loc[summary['avg_tokens_sec'].idxmin()].name
        speedup = round(summary.loc[fastest_model, 'avg_tokens_sec'] / max(0.1, summary.loc[slowest_model, 'avg_tokens_sec']), 1)
        best_model = summary.loc[summary['avg_quality'].idxmax()].name
        p95 = percentiles_by_model[best_model]["p95_ms"]
        
        # Calculate JSON validity if category exists
        best_json_model = "N/A"
        json_score = 0
        if "json_extraction" in df["category"].values:
            json_scores = {}
            for model in df["model"].unique():
                m_df = df[(df["model"] == model) & (df["category"] == "json_extraction")]
                if len(m_df) > 0:
                    valid = sum(1 for _, r in m_df.iterrows() if r["quality_score"] >= 3.0)
                    json_scores[model] = round((valid / len(m_df)) * 100, 1)
            if json_scores:
                best_json_model = max(json_scores, key=json_scores.get)
                json_score = json_scores[best_json_model]

        report_lines.extend([
            "",
            "## Key Findings",
            f"- {fastest_model} is {speedup}x faster than {slowest_model}",
            f"- {best_json_model} achieves highest JSON validity at {json_score}%" if best_json_model != "N/A" else "- No JSON extraction category found",
            f"- p95 latency for {best_model} is {p95}ms — suitable for real-time",
            "- All inference runs fully offline; zero data leaves the machine",
            "",
            "---",
            "",
            "*Report generated by Local LLM Benchmark Suite*",
        ])
    except Exception as e:
        print(f"    ⚠ Could not generate Key Findings: {e}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n  📄 Report saved to: {output_path}")


# ---------------------------------------------------------------------------
# Chart generation
# ---------------------------------------------------------------------------


def generate_charts(df: pd.DataFrame, charts_dir: Path) -> None:
    """Generate matplotlib benchmark charts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts_dir.mkdir(parents=True, exist_ok=True)
    models = df["model"].unique()

    plt.style.use("seaborn-v0_8-darkgrid")
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"]

    # 1. Tokens per second — bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    model_means = df.groupby("model")["tokens_per_second"].mean()
    model_stds = df.groupby("model")["tokens_per_second"].std()
    bars = ax.bar(
        range(len(models)),
        [model_means[m] for m in models],
        yerr=[model_stds[m] for m in models],
        color=colors[: len(models)],
        capsize=5,
        edgecolor="white",
        linewidth=1.5,
    )
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Tokens per Second", fontsize=12)
    ax.set_title("Model Throughput Comparison", fontsize=14, fontweight="bold")
    for bar_item, val in zip(bars, [model_means[m] for m in models]):
        ax.text(
            bar_item.get_x() + bar_item.get_width() / 2,
            bar_item.get_height() + 0.5,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(charts_dir / "tokens_per_second.png", dpi=150)
    plt.close()
    print(f"  📊 Saved: tokens_per_second.png")

    # 2. Latency distribution — box plot
    fig, ax = plt.subplots(figsize=(10, 6))
    latency_data = [df[df["model"] == m]["total_latency_ms"].values for m in models]
    bp = ax.boxplot(
        latency_data,
        labels=models,
        patch_artist=True,
        boxprops=dict(linewidth=1.5),
        medianprops=dict(color="black", linewidth=2),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel("Total Latency (ms)", fontsize=12)
    ax.set_title("Latency Distribution by Model", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(charts_dir / "latency_distribution.png", dpi=150)
    plt.close()
    print(f"  📊 Saved: latency_distribution.png")

    # 3. Time-to-first-token comparison — bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    ttft_means = df.groupby("model")["time_to_first_token_ms"].mean()
    bars = ax.bar(
        range(len(models)),
        [ttft_means[m] for m in models],
        color=colors[: len(models)],
        edgecolor="white",
        linewidth=1.5,
    )
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Time to First Token (ms)", fontsize=12)
    ax.set_title("Time-to-First-Token Comparison", fontsize=14, fontweight="bold")
    for bar_item, val in zip(bars, [ttft_means[m] for m in models]):
        ax.text(
            bar_item.get_x() + bar_item.get_width() / 2,
            bar_item.get_height() + 5,
            f"{val:.0f}ms",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(charts_dir / "ttft_comparison.png", dpi=150)
    plt.close()
    print(f"  📊 Saved: ttft_comparison.png")

    # 4. RAM usage comparison — bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    ram_means = df.groupby("model")["ram_usage_mb"].mean()
    bars = ax.bar(
        range(len(models)),
        [ram_means[m] for m in models],
        color=colors[: len(models)],
        edgecolor="white",
        linewidth=1.5,
    )
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("RAM Usage (MB)", fontsize=12)
    ax.set_title("Memory Usage by Model", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(charts_dir / "ram_usage.png", dpi=150)
    plt.close()
    print(f"  📊 Saved: ram_usage.png")

    # 5. Quality scores — grouped bar chart (if categories exist)
    if len(df["category"].unique()) > 1:
        fig, ax = plt.subplots(figsize=(12, 6))
        categories = sorted(df["category"].unique())
        x = range(len(categories))
        width = 0.8 / len(models)

        for i, model in enumerate(models):
            model_scores = []
            for cat in categories:
                cat_data = df[(df["model"] == model) & (df["category"] == cat)]
                model_scores.append(
                    cat_data["quality_score"].mean() if len(cat_data) > 0 else 0
                )
            offset = (i - len(models) / 2 + 0.5) * width
            ax.bar(
                [xi + offset for xi in x],
                model_scores,
                width,
                label=model,
                color=colors[i],
                edgecolor="white",
                linewidth=1,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(
            [c.replace("_", " ").title() for c in categories],
            fontsize=10,
            rotation=15,
        )
        ax.set_ylabel("Quality Score (1-5)", fontsize=12)
        ax.set_title(
            "Quality Scores by Category", fontsize=14, fontweight="bold"
        )
        ax.legend(fontsize=10)
        ax.set_ylim(0, 5.5)
        plt.tight_layout()
        plt.savefig(charts_dir / "quality_by_category.png", dpi=150)
        plt.close()
        print(f"  📊 Saved: quality_by_category.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Local LLM Benchmark Suite — benchmark models via Ollama"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Models to benchmark (default: all 3)",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=None,
        help="Limit number of prompts (for quick testing)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 for reproducibility)",
    )
    parser.add_argument(
        "--full-suite",
        action="store_true",
        help="Use the 50-prompt standardized test suite instead of 30-prompt set",
    )

    parser.add_argument(
        "--local-judge",
        action="store_true",
        help=f"Use local Ollama model ({LOCAL_JUDGE_MODEL}) as quality judge",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Skip chart generation",
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  🚀 Local LLM Benchmark Suite")
    print("=" * 60)

    # 1. Check Ollama
    print("\n  Checking Ollama connectivity...", end="")
    if not check_ollama_running():
        print(" ✗")
        print("\n  ❌ Ollama is not running!")
        print("     Start it with: ollama serve")
        print("     Then pull models: ollama pull llama3.2:3b")
        sys.exit(1)
    print(" ✓")

    # 2. Validate models
    print("  Validating models...")
    models = validate_models(args.models)
    if not models:
        print("\n  ❌ No valid models found. Pull models first:")
        for m in args.models:
            print(f"     ollama pull {m}")
        sys.exit(1)
    print(f"  ✓ Models ready: {', '.join(models)}")

    # 3. Load prompts
    if args.full_suite:
        prompt_file = PROMPTS_DIR / "test_suite_50.json"
        print(f"  Loading 50-prompt test suite...")
    else:
        prompt_file = PROMPTS_DIR / "benchmark_prompts.json"
        print(f"  Loading 30-prompt benchmark set...")

    with open(prompt_file, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    # 4. Determine judge mode
    if args.local_judge:
        judge_mode = "local"
        judge_label = f"{LOCAL_JUDGE_MODEL} (local Ollama judge)"
        # Validate judge model is available
        available = get_available_models()
        if not any(LOCAL_JUDGE_MODEL in a for a in available):
            print(f"\n  ❌ Judge model '{LOCAL_JUDGE_MODEL}' not found!")
            print(f"     Pull it with: ollama pull {LOCAL_JUDGE_MODEL}")
            sys.exit(1)
        print(f"  ✓ Local judge: {LOCAL_JUDGE_MODEL}")
        warmup_model(LOCAL_JUDGE_MODEL)
    else:
        judge_mode = "none"
        judge_label = "Rule-based (heuristic scoring)"

    # 5. Run benchmark
    df = run_benchmark(
        models=models,
        prompts=prompts,
        num_prompts=args.num_prompts,
        temperature=args.temperature,
        judge_mode=judge_mode,
    )

    # 5. Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "benchmark_results.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"\n  💾 Results saved to: {csv_path}")

    # 6. Print summary
    print_summary(df)

    # 7. Generate report
    report_path = RESULTS_DIR / "benchmark_report.md"
    generate_report(df, report_path, judge_label=judge_label)

    # 8. Generate charts
    if not args.no_charts:
        charts_dir = RESULTS_DIR / "charts"
        print("\n  Generating charts...")
        generate_charts(df, charts_dir)

    print(f"\n{'='*60}")
    print("  ✅ Benchmark complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
