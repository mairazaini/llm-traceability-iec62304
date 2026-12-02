"""llm/llm_client.py — Ollama (pass 1) and GPT-4o (pass 2) callers."""
import os
import re
import requests

try:
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
except Exception:
    _client = None


def ask_ollama_pass1(prompt: str, model: str = "mistral") -> int:
    """Local Mistral inference. Returns an integer score 1-5."""
    try:
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        resp.raise_for_status()
        raw = resp.json().get("response", "").strip()
        m = re.search(r"[1-5]", raw)
        return int(m.group()) if m else 1
    except Exception as e:
        print(f"  [ollama] error: {e}")
        return 1


def ask_gpt4o_pass2(prompt: str) -> dict:
    """Cloud GPT-4o inference. Returns structured verdict dict."""
    if _client is None:
        return {"verdict": "NOT_LINK", "confidence": 0, "rationale": "no client", "coverage_type": "none"}
    try:
        resp = _client.chat.completions.create(
            model="gpt-4o-2024-08-06",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=300,
        )
        return _parse(resp.choices[0].message.content.strip())
    except Exception as e:
        print(f"  [gpt-4o] error: {e}")
        return {"verdict": "NOT_LINK", "confidence": 0, "rationale": str(e), "coverage_type": "none"}


def _parse(raw: str) -> dict:
    out = {"verdict": "NOT_LINK", "confidence": 0, "rationale": "", "coverage_type": "none"}
    for line in raw.splitlines():
        if line.startswith("VERDICT:"):
            out["verdict"] = line.split(":", 1)[1].strip()
        elif line.startswith("CONFIDENCE:"):
            m = re.search(r"\d+", line)
            if m:
                out["confidence"] = int(m.group())
        elif line.startswith("RATIONALE:"):
            out["rationale"] = line.split(":", 1)[1].strip()
        elif line.startswith("COVERAGE_TYPE:"):
            out["coverage_type"] = line.split(":", 1)[1].strip()
    return out
