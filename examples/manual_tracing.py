"""Manual tracing — full control over trace and span creation.

Use this pattern when you want fine-grained control over what gets traced,
or when your framework isn't auto-instrumented.

Usage:
    pip install preval
    export PREVAL_API_KEY="pk_..."
    python manual_tracing.py
"""

import os
import time
from preval import PrevalObserve

observe = PrevalObserve(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "manual-example"),
)

# Create a trace with nested spans
with observe.trace("manual-demo-001", modality="voice", agent_name="support-bot") as t:
    # Simulate an STT span
    with t.span("transcribe", type="stt", provider="deepgram") as stt:
        time.sleep(0.1)  # simulate processing
        stt.set_output("Hello, I need help with my order", confidence=0.97)

    # Simulate an LLM span
    with t.span("generate", type="llm", provider="openai", model="gpt-4o") as llm:
        time.sleep(0.2)  # simulate processing
        llm.set_output("I'd be happy to help with your order. Could you provide your order number?")
        llm.set_tokens(input=45, output=18)
        llm.set_cost(0.0012)

    # Simulate a TTS span
    with t.span("synthesize", type="tts", provider="elevenlabs") as tts:
        time.sleep(0.15)  # simulate processing
        tts.set_output("audio_generated", duration_ms=1200)

    # Add a custom event
    t.event("user_satisfaction", properties={"score": 4.5, "feedback": "quick response"})

# Flush and shut down
observe.shutdown()

print("Manual trace created with 3 spans (STT → LLM → TTS) + 1 event")
print("✓ Trace sent to Preval — check the waterfall view in your dashboard")
