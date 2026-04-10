"""Pipecat voice pipeline with Preval tracing.

Pipecat is a framework for building voice and multimodal AI agents.
Preval auto-traces via OpenTelemetry since Pipecat uses standard LLM clients.

Usage:
    pip install preval[opentelemetry] pipecat-ai[daily,openai,silero]
    export OPENAI_API_KEY="sk-..."
    export DAILY_API_KEY="..."  # for Daily.co transport
    export PREVAL_API_KEY="pk_..."
    python pipecat_voice.py
"""

import os
import asyncio
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "pipecat-example"),
)
p.init_opentelemetry()

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.services.openai import OpenAILLMService
from pipecat.transports.services.daily import DailyParams, DailyTransport


async def main():
    transport = DailyTransport(
        room_url=os.getenv("DAILY_ROOM_URL", ""),
        token=os.getenv("DAILY_TOKEN", ""),
        bot_name="Preval Bot",
        params=DailyParams(audio_out_enabled=True),
    )

    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        model="gpt-4.1-mini",
    )

    pipeline = Pipeline([
        transport.input(),
        llm,
        transport.output(),
    ])

    task = PipelineTask(pipeline)
    runner = PipelineRunner()

    print("Pipecat voice pipeline started — all LLM calls traced by Preval")
    await runner.run(task)


if __name__ == "__main__":
    asyncio.run(main())
