"""Ollama (local LLM) with Preval tracing.

Usage:
    pip install preval[opentelemetry] openai
    # Make sure Ollama is running: ollama serve
    export PREVAL_API_KEY="pk_..."
    python ollama_chat.py
"""

from _common import init_preval

p = init_preval("ollama-example")
p.init_opentelemetry()

from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

response = client.chat.completions.create(
    model="llama3.2",
    messages=[
        {"role": "user", "content": "What is observability? One sentence."},
    ],
)

print(response.choices[0].message.content)
print("\n✓ Trace sent to Preval")
