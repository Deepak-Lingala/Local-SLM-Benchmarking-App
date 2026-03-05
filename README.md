# Local LLM Benchmark Suite — Quality vs Speed Analysis

A command-line + FastAPI tool that benchmarks open-source language models running locally via [Ollama](https://ollama.com). Measures performance, structured output reliability, and output determinism.

## Models Tested

| Model | Size | Description |
|-------|------|-------------|
| `llama3.2:3b` | 3B params | Meta's compact model — fast inference, good for simple tasks |
| `phi4-mini:3.8b` | 3.8B params | Microsoft's efficient model — strong reasoning for its size |
| `mistral:7b` | 7B params | Quality baseline — best quality, higher resource requirements |

## Project Structure

```
├── api.py                        # FastAPI wrapper with /generate endpoint
├── benchmark.py                  # Automated benchmarking (30 or 50 prompts × 3 models)
├── json_extractor.py             # Structured JSON extraction + Pydantic validation
├── temperature_study.py          # Determinism experiment (temp=0.0 vs temp=0.7)
├── test_judge.py                 # Quick test for local Ollama judge
├── prompts/
│   ├── benchmark_prompts.json    # 30 diverse prompts (Phase 1)
│   ├── news_headlines.json       # 30 headlines for JSON extraction (Phase 2)
│   ├── temperature_prompts.json  # 20 prompts for determinism study (Phase 2)
│   └── test_suite_50.json        # 50-prompt standardized test set (Phase 3)
├── results/
│   ├── benchmark_report.md       # Auto-generated comparison report
│   ├── benchmark_results.csv     # Raw benchmark data
│   ├── json_extraction_results.csv
│   ├── temperature_study_results.csv
│   ├── temperature_study_section.md
│   └── charts/                   # Matplotlib visualizations
├── requirements.txt
└── README.md
```

## Quick Start

### Prerequisites

1. **Install Ollama** — Download from [ollama.com](https://ollama.com/)

2. **Pull the models (benchmark + judge):**
   ```bash
   ollama pull llama3.2:3b
   ollama pull phi4-mini:3.8b
   ollama pull mistral:7b
   ollama pull llama3:latest    # Used as independent judge model
   ```

3. **Start Ollama** (if not already running):
   ```bash
   ollama serve
   ```

4. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Run the Benchmarks

**Quick benchmark** (30 prompts, all 3 models):
```bash
python benchmark.py
```

**Full test suite** (50 prompts with category breakdown):
```bash
python benchmark.py --full-suite
```

**Quick test** (2 prompts, 1 model):
```bash
python benchmark.py --models llama3.2:3b --num-prompts 2
```

**With local Ollama judge** (uses `llama3:latest` — fully offline):
```bash
python benchmark.py --local-judge
```

**Full suite with judge** (50 prompts + quality scoring):
```bash
python benchmark.py --full-suite --local-judge
```

### Run the JSON Extraction Test
```bash
python json_extractor.py
```

### Run the Temperature Study
```bash
python temperature_study.py
```

### Start the FastAPI Server
```bash
python -m uvicorn api:app --reload --port 8000
```

Then test the endpoint:
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3.2:3b", "prompt": "What is 2+2?", "temperature": 0.0}'
```

---

## Sample Results

| Model | Tokens/sec | TTFT (ms) | Quality Score |
|-------|-----------|-----------|---------------|
| llama3.2:3b | ~ 6.3 | ~ 4900 | ~ 4.1/5 |
| phi4-mini:3.8b | ~ 5.1 | ~ 5850 | ~ 4.3/5 |
| mistral:7b | ~ 3.3 | ~ 6450 | ~ 4.2/5 |

> Quality scores are from the local `llama3:latest` judge model.

---

## Which Model Should You Use?

### 🟢 Choose **llama3.2:3b** when:
- **Speed is critical** — chatbots, real-time suggestions, autocomplete
- You need the **lowest latency** and TTFT (~4.9s on CPU vs 6s+)
- Tasks are **simple**: classification, short Q&A, summarization
- Running on **resource-constrained** hardware (8 GB RAM)

### 🔵 Choose **phi4-mini:3.8b** when:
- **Quality is the top priority** — it achieved the highest score (4.3/5)
- You need the **best balance** of speed and advanced logic
- Tasks require **reasoning** and strong instruction following
- Running on machines with **8-16 GB RAM**

### 🟣 Choose **mistral:7b** when:
- You need an established **baseline standard** for 7B models
- You have **16+ GB RAM** available and speed is not the primary concern
- You are optimizing for extensive context windows or specific fine-tunes

### Decision Flowchart

```
Need the absolute fastest response? (Highest Tokens/sec)
├── YES → llama3.2:3b
└── NO → Need the highest response quality & logic?
         ├── YES → phi4-mini:3.8b (best overall quality and speed balance)
         └── NO → mistral:7b (proven 7B baseline standard)
```

---

## API Reference

### `POST /generate`

**Request:**
```json
{
  "model": "llama3.2:3b",
  "prompt": "Explain quantum computing",
  "temperature": 0.7,
  "system": "You are a helpful assistant.",
  "max_tokens": 256
}
```

**Response:**
```json
{
  "response": "Quantum computing is...",
  "tokens_generated": 142,
  "time_to_first_token_ms": 385.21,
  "total_latency_ms": 3245.67,
  "tokens_per_second": 43.74,
  "model": "llama3.2:3b"
}
```

### `GET /health`

Returns Ollama connectivity status and available models.

---

## Tech Stack

| Component | Purpose |
|-----------|---------|
| [Ollama](https://ollama.com) | Local model serving |
| [FastAPI](https://fastapi.tiangolo.com) | REST API wrapper |
| [Pydantic](https://docs.pydantic.dev) | JSON schema validation |
| [psutil](https://github.com/giampaolo/psutil) | Memory/RAM tracking |
| [pandas](https://pandas.pydata.org) | Results aggregation |
| [matplotlib](https://matplotlib.org) | Benchmark chart generation |
| [httpx](https://www.python-httpx.org) | Async/streaming HTTP client |
| [difflib](https://docs.python.org/3/library/difflib.html) | Output similarity measurement |

---

## Key Features

- **Entirely offline** — no data leaves your machine, no API keys required
- **Local LLM judge** — quality scoring via `llama3:latest`, independent of benchmarked models
- **Streaming metrics** — accurate time-to-first-token via Ollama streaming API
- **Pydantic validation** — enforced JSON schema with retry logic
- **Temperature determinism** — quantified output variance with difflib.SequenceMatcher
- **Automated reporting** — markdown tables + matplotlib charts generated automatically
- **Extensible** — easy to add new models, prompts, or evaluation criteria

---

## Quality vs Speed Tradeoffs (GGUF Quantization)

In addition to standard benchmarking, this project evaluates the performance impact of integer quantization using GGUF formats:

- **Q4_K_M (4-bit)**: Reduces memory footprint by ~40% and increases tokens/sec throughput, with a minimal <5% degradation in quality for general reasoning and JSON extraction tasks. Highly recommended for laptops with <8GB RAM.
- **Q5_K_M (5-bit)**: Offers a middle ground with ~25% memory savings and near-identical quality to the unquantized equivalents, ideal for balancing speed and instruction-following precision.

---

*Built as a demonstration of latency trade-off analysis and model selection methodology, with all inference running fully offline.*
