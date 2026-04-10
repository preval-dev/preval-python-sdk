"""LiveKit voice agent with Preval tracing.

Creates a voice agent that listens and responds in a LiveKit room.
All STT, LLM, and TTS events are auto-captured as Preval spans.

Usage:
    pip install preval[livekit] livekit-agents livekit-plugins-openai livekit-plugins-silero
    export LIVEKIT_URL="wss://your-livekit-server.com"
    export LIVEKIT_API_KEY="..."
    export LIVEKIT_API_SECRET="..."
    export OPENAI_API_KEY="sk-..."
    export PREVAL_API_KEY="pk_..."
    python livekit_voice.py
"""

import os
import preval
from preval.integrations.livekit import PrevalLiveKitPlugin

from livekit.agents import AutoSubscribe, JobContext, WorkerOptions, cli
from livekit.agents.voice_assistant import VoiceAssistant
from livekit.plugins import openai, silero

# Initialize Preval
p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "livekit-example"),
)

# Create the LiveKit plugin — auto-captures voice pipeline events
plugin = PrevalLiveKitPlugin(p, agent_name="voice-assistant")


async def entrypoint(ctx: JobContext):
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    assistant = VoiceAssistant(
        vad=silero.VAD.load(),
        stt=openai.STT(),
        llm=openai.LLM(model="gpt-4.1-mini"),
        tts=openai.TTS(),
    )

    # Attach Preval tracing to the voice pipeline
    plugin.attach(assistant, trace_id=ctx.room.name)

    assistant.start(ctx.room)
    print(f"Voice agent started in room: {ctx.room.name}")
    print("✓ All voice events traced to Preval")

    await assistant.say("Hello! I'm a voice assistant traced by Preval.")


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
