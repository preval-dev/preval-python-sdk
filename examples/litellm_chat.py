"""LiteLLM (unified API for 100+ LLMs) with Preval tracing.

Usage:
    pip install preval[opentelemetry] litellm
    export OPENAI_API_KEY="sk-..."
    export PREVAL_API_KEY="pk_..."
    python litellm_chat.py
"""

from _common import init_preval

p = init_preval("litellm-example")
p.init_opentelemetry()

import litellm

response = litellm.completion(
    model="gpt-4.1-mini",
    messages=[
        {"role": "user", "content": "What is LiteLLM? One sentence."},
    ],
)

print(response.choices[0].message.content)
print("\n✓ Trace sent to Preval")
