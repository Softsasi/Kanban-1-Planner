"""Standalone inference client for Kanban-1-Planner via Ollama OpenAI-compatible API."""

import os
from openai import OpenAI

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Softsasi/kanban-1-planner")
SYSTEM_PROMPT = 'You are Kanban-1-Planner, a schema-strict Export v1 JSON Kanban board planner. Output ONLY raw valid JSON matching Softsasi Kanban Export v1 schema.'


def predict(prompt: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


if __name__ == "__main__":
    sample = 'Create a 3-column sprint board (Backlog, In Progress, Done) for launching a payment gateway.'
    print(predict(sample))
