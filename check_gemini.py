"""Diagnose Gemini API problems: tries each model with a tiny request and prints the exact result.
Run from the resume-jd-matcher folder:   python check_gemini.py
"""

import tomllib
from pathlib import Path

from google import genai
from google.genai import errors

secrets = tomllib.loads((Path(__file__).parent / ".streamlit" / "secrets.toml").read_text(encoding="utf-8"))
key = secrets.get("GEMINI_API_KEY", "")
print(f"Key found: {'yes' if key else 'NO'}  (starts with {key[:6]}..., length {len(key)})")

models = [secrets.get("GEMINI_MODEL", "gemini-flash-latest"),
          "gemini-flash-latest", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"]
client = genai.Client(api_key=key)

for m in dict.fromkeys(models):           # unique, keep order
    try:
        r = client.models.generate_content(model=m, contents="Reply with just the word OK")
        print(f"  OK    {m:<26} -> {r.text.strip()[:20]}")
    except errors.APIError as e:
        print(f"  FAIL  {m:<26} -> {e.code} {e.status}: {str(e.message)[:150]}")
    except Exception as e:
        print(f"  FAIL  {m:<26} -> {type(e).__name__}: {str(e)[:150]}")
