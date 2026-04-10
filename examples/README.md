# Preval SDK Examples

Sample applications showing how to instrument various AI frameworks with [Preval](https://preval.dev).

## Setup

```bash
# 1. Get your API key from https://preval.dev → Settings → API Keys
export PREVAL_API_KEY="pk_..."
export PREVAL_PROJECT="my-project"

# 2. Install preval with the integration you need
pip install preval[opentelemetry]   # covers OpenAI, Anthropic, Groq, Mistral, LlamaIndex, Bedrock, etc.
pip install preval[langchain]       # for LangChain
pip install preval[crewai]          # for CrewAI
pip install preval[livekit]         # for LiveKit voice agents

# 3. Set your LLM provider API key
export OPENAI_API_KEY="sk-..."
# or ANTHROPIC_API_KEY, GROQ_API_KEY, etc.
```

## Examples

### Auto-instrumented via OpenTelemetry (one-line setup)

These all use `p.init_opentelemetry()` which auto-traces 20+ providers:

| Example | Framework | Run |
|---------|-----------|-----|
| [openai_chat.py](openai_chat.py) | OpenAI | `python openai_chat.py` |
| [anthropic_chat.py](anthropic_chat.py) | Anthropic | `python anthropic_chat.py` |
| [groq_chat.py](groq_chat.py) | Groq | `python groq_chat.py` |
| [litellm_chat.py](litellm_chat.py) | LiteLLM (any provider) | `python litellm_chat.py` |
| [llamaindex_rag.py](llamaindex_rag.py) | LlamaIndex | `python llamaindex_rag.py` |
| [mistral_chat.py](mistral_chat.py) | Mistral | `python mistral_chat.py` |
| [ollama_chat.py](ollama_chat.py) | Ollama (local) | `python ollama_chat.py` |
| [bedrock_chat.py](bedrock_chat.py) | AWS Bedrock | `python bedrock_chat.py` |
| [together_chat.py](together_chat.py) | Together AI | `python together_chat.py` |
| [openrouter_chat.py](openrouter_chat.py) | OpenRouter | `python openrouter_chat.py` |
| [vertex_chat.py](vertex_chat.py) | Google Vertex AI | `python vertex_chat.py` |
| [google_genai.py](google_genai.py) | Google Generative AI | `python google_genai.py` |

### Framework-specific integrations

| Example | Framework | Run |
|---------|-----------|-----|
| [langchain_rag.py](langchain_rag.py) | LangChain | `python langchain_rag.py` |
| [crewai_agents.py](crewai_agents.py) | CrewAI | `python crewai_agents.py` |
| [livekit_voice.py](livekit_voice.py) | LiveKit voice agent | `python livekit_voice.py` |
| [pipecat_voice.py](pipecat_voice.py) | Pipecat voice pipeline | `python pipecat_voice.py` |
| [autogen_chat.py](autogen_chat.py) | AutoGen | `python autogen_chat.py` |
| [haystack_rag.py](haystack_rag.py) | Haystack | `python haystack_rag.py` |

### Manual tracing

| Example | Description | Run |
|---------|-------------|-----|
| [manual_tracing.py](manual_tracing.py) | Full control over trace/span creation | `python manual_tracing.py` |

## How it works

Most examples follow this 3-line pattern:

```python
import preval

p = preval.init(api_key="pk_...", project="my-project")
p.init_opentelemetry()

# Your existing code — zero changes needed
```

After running any example, open https://preval.dev and you'll see the trace within seconds.
