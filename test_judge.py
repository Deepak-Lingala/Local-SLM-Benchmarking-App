"""Quick test to verify the local Ollama judge (llama3:latest) is working."""
import httpx
import re

OLLAMA_BASE_URL = "http://localhost:11434"
JUDGE_MODEL = "llama3:latest"

print(f"Testing local judge: {JUDGE_MODEL}")
print(f"Ollama URL: {OLLAMA_BASE_URL}")

# Test prompt and response to score
test_prompt = "What is 2+2?"
test_response = "2+2 equals 4."

judge_prompt = f"""Rate the following AI response on a scale of 1-5.

Question: {test_prompt}
Response: {test_response}

Scoring criteria:
- 5: Completely accurate, clear, and well-structured
- 4: Mostly accurate with minor issues
- 3: Partially correct but missing key details
- 2: Significant errors or very incomplete
- 1: Wrong or irrelevant

Respond with ONLY a single number (1, 2, 3, 4, or 5). Nothing else."""

try:
    payload = {
        "model": JUDGE_MODEL,
        "prompt": judge_prompt,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 10},
    }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload)
        resp.raise_for_status()
        result = resp.json()

    raw = result.get("response", "").strip()
    print(f"\nRaw response: {raw}")

    match = re.search(r"[1-5]", raw)
    if match:
        score = float(match.group())
        print(f"Parsed score: {score}/5")
        print("\n✅ Local judge is working!")
    else:
        print(f"⚠  Could not parse score from: {raw}")
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
