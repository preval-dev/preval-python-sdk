# Changelog

All notable changes to the `preval` Python SDK will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0a1] - 2026-04-10

First public alpha release.

### Added

- `PrevalObserve` core client with async batch transport
- Convenience `preval.init(api_key, project)` entry point
- Manual tracing API: `observe.trace(...)` context manager with nested spans and events
- `init_opentelemetry()` — auto-instruments 20+ LLM providers via OpenLLMetry
- Integrations:
  - OpenAI chat completions (`p.instrument_openai()`)
  - OpenAI Assistants API (`p.wrap_openai_assistants(client)`)
  - LangChain (`p.langchain_handler()`)
  - CrewAI (`instrument_crew(crew, observe)`)
  - LiveKit VoicePipelineAgent (`PrevalLiveKitPlugin`)
  - Vapi webhooks (`VapiWebhookHandler` + `create_vapi_router()` for FastAPI)
  - Deepgram STT (`p.instrument_deepgram()`)
- PEP 561 type marker (`py.typed`) for downstream type checkers
- Optional dependency groups for each integration
