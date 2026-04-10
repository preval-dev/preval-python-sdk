"""OpenAI chat completion with Preval tracing.

Usage:
    pip install preval[opentelemetry] openai
    export OPENAI_API_KEY="sk-..."
    export PREVAL_API_KEY="pk_..."
    python openai_chat.py
"""

import os
import preval

# Initialize Preval — auto-instruments all OpenAI calls
p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "openai-example"),
)
p.init_opentelemetry()

# Your normal OpenAI code — zero changes needed
from openai import OpenAI

client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain observability in 3 sentences."},
    ],
)

print(response.choices[0].message.content)
print("\n✓ Trace sent to Preval — check your dashboard at https://preval.dev")
