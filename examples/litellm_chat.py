"""LiteLLM (unified API for 100+ LLMs) with Preval tracing.

LiteLLM lets you call any LLM with the OpenAI format.
Preval auto-traces the underlying provider call.

Usage:
    pip install preval[opentelemetry] litellm
    export OPENAI_API_KEY="sk-..."   # or any provider key
    export PREVAL_API_KEY="pk_..."
    python litellm_chat.py
"""

import os
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "litellm-example"),
)
p.init_opentelemetry()

import litellm

# LiteLLM routes to any provider — just change the model string
response = litellm.completion(
    model="gpt-4.1-mini",  # or "anthropic/claude-sonnet-4-20250514", "groq/llama-3.3-70b", etc.
    messages=[
        {"role": "user", "content": "What is LiteLLM? One sentence."},
    ],
)

print(response.choices[0].message.content)
print("\n✓ Trace sent to Preval")
