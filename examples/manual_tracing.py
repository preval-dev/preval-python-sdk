"""Manual tracing — full control over trace and span creation.

Usage:
    pip install preval
    export PREVAL_API_KEY="pk_..."
    python manual_tracing.py
"""

import time
from _common import init_preval

p = init_preval("manual-example")

with p.trace("manual-demo-001", modality="voice", agent_name="support-bot") as t:
    with t.span("transcribe", type="stt", provider="deepgram") as stt:
        time.sleep(0.1)
        stt.set_output("Hello, I need help with my order", confidence=0.97)

    with t.span("generate", type="llm", provider="openai", model="gpt-4o") as llm:
        time.sleep(0.2)
        llm.set_output("I'd be happy to help. Could you provide your order number?")
        llm.set_tokens(input=45, output=18)
        llm.set_cost(0.0012)

    with t.span("synthesize", type="tts", provider="elevenlabs") as tts:
        time.sleep(0.15)
        tts.set_output("audio_generated", duration_ms=1200)

    t.event("user_satisfaction", properties={"score": 4.5})

p.shutdown()

print("Manual trace: 3 spans (STT → LLM → TTS) + 1 event")
print("✓ Trace sent to Preval")
