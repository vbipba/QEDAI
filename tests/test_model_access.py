"""Opt-in Gemini connectivity diagnostic.

This module intentionally has no import-time provider calls, so normal test
collection cannot leak credentials, spend API quota, or depend on the network.
Run it manually only after setting ``GOOGLE_API_KEY``.
"""

from __future__ import annotations

import os


def main() -> int:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    model_name = os.getenv("QEDAI_MODEL_NAME", "models/gemini-flash-latest").strip()
    if not api_key:
        print("GOOGLE_API_KEY is not set; provider diagnostic skipped.")
        return 2

    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.0,
    )
    response = llm.invoke("Return only the integer result of 1 + 1.")
    print(response.content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
