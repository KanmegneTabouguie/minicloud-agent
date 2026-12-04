# minicloud-agent

[![CI](https://github.com/KanmegneTabouguie/minicloud-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/KanmegneTabouguie/minicloud-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)

> A **LangGraph ReAct research agent** served as an OpenAI-compatible API — drop it into
> Open WebUI / LiteLLM as `model: research-agent`. It searches an internal knowledge base
> first (RAG), falls back to the web, **streams its reasoning steps**, and returns the answer
> **with structured citations**. Built for production: resilient tools (timeout / retry /
> circuit breaker), optional Langfuse tracing, input guardrails, and a RAGAS eval harness.

**Runs anywhere** — point it at any OpenAI-compatible endpoint (the platform's LiteLLM
gateway, `api.openai.com`, or a local Ollama `/v1`); every other dependency degrades
gracefully, so a missing RAG backend or Langfuse never breaks a request.

---

## Why it's more than a wrapper

| Capability | How |
|---|---|
| **Structured output** | `/v1/agent/run` returns `{answer, citations[], tool_calls[], iterations}` as JSON — the `[N]` markers are mapped back to their source documents, so answers are auditable, not just prose. |
| **Streams its reasoning** | with `stream: true` the SSE feed shows each tool call + observation *before* the final answer — the UI shows the agent working, not a spinner. |
| **Resilient tools** | the RAG backend is wrapped in timeout + bounded retry + a **circuit breaker** that fails fast when the dependency is down, so the agent degrades to web-search instead of hanging. |
| **Observability** | optional **Langfuse** tracing on every LLM + tool step — enabled by env, a no-op (same code path) without it. |
| **Guardrails** | input validated (non-empty, size-capped) before tokens are spent; bounded ReAct iterations; request timeout. |
| **Measured quality** | a **RAGAS** eval harness (`eval/`) scores answers (faithfulness, answer-relevancy) against a golden set and can gate a release. |

## Architecture

```
Open WebUI / any OpenAI client
        │  model: research-agent  (stream: true → step-by-step reasoning)
        ▼
  minicloud-agent (FastAPI)  ──►  /v1/chat/completions   (OpenAI-compatible)
        │                         /v1/agent/run           (structured: answer + citations)
        │  LangGraph ReAct loop (guardrails + Langfuse)
        ├── rag_search ──► RAG backend   (timeout · retry · circuit breaker)
        └── web_search ──► DuckDuckGo    (timeout · retry)
        │
        ▼
  any OpenAI-compatible gateway (LiteLLM / OpenAI / Ollama)
```

| Concern | Choice |
|---|---|
| Runtime | Python 3.12 · FastAPI + uvicorn |
| Agent | LangGraph `create_react_agent` (ReAct) |
| LLM routing | any OpenAI-compatible endpoint (LiteLLM default) |
| Tools | `rag_search` (internal KB) + `web_search` (DuckDuckGo), both resilient |
| Tracing | Langfuse (optional) |
| Eval | RAGAS (faithfulness, answer-relevancy) |

## Getting Started

```bash
pip install -r requirements.txt

# point at any OpenAI-compatible endpoint
export OPENAI_BASE_URL=https://api.openai.com   OPENAI_API_KEY=sk-...
export AGENT_DEFAULT_MODEL=gpt-4o-mini

# one-shot CLI demo (prints structured JSON: answer + citations + tool trace)
make cli Q="What does Solvency II require for the SCR?"

# or serve the API
make run      # :8080 — POST /v1/chat/completions  or  /v1/agent/run

# lint + tests (no cluster, no LLM needed — heavy deps are stubbed)
pip install -r requirements-test.txt
make lint && make test
```

## Testing

| Layer | What | Needs |
|---|---|---|
| **L0** | ruff lint + Dockerfile hadolint | — |
| **L1** | unit — tools resilience/circuit-breaker, graph wiring (LLM mocked), schemas | — |
| **L3** | contract — responses match the OpenAI chat shape Open WebUI expects | — |
| **eval** | RAGAS answer-quality vs a golden set (`eval/`) | a live LLM |

`tests/conftest.py` stubs langgraph/langchain so the whole suite runs in CI in seconds with
no cluster and no model. `make eval` is the opt-in quality gate against a real endpoint.

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness (+ whether Langfuse is active) |
| GET | `/ready` | Readiness |
| GET | `/v1/models` | Lists agent models |
| POST | `/v1/chat/completions` | OpenAI-compatible chat; `stream: true` streams reasoning steps |
| POST | `/v1/agent/run` | **Structured**: `{answer, citations[], tool_calls[], iterations}` |

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `LITELLM_BASE_URL` / `OPENAI_BASE_URL` | `http://litellm.ai.svc.cluster.local:4000` | OpenAI-compatible endpoint |
| `LITELLM_API_KEY` / `OPENAI_API_KEY` | `sk-agent-internal` | API key |
| `AGENT_DEFAULT_MODEL` | `mistral-small` | Default model for tool-calling |
| `AGENT_MAX_ITERATIONS` | `6` | Max ReAct iterations per request |
| `AGENT_MAX_INPUT_CHARS` | `8000` | Input guardrail |
| `RAG_INGEST_URL` | `http://rag-ingest.ai.svc.cluster.local:8001` | RAG backend (optional) |
| `AGENT_TOOL_TIMEOUT_S` / `AGENT_TOOL_RETRIES` | `10` / `2` | Tool resilience |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | — | Enable Langfuse tracing when both set |

## CI

A standalone GitHub Actions workflow runs ruff + hadolint + the unit/contract suite on every
push — fast, no cluster. The container build → registry → cosign/SBOM pipeline lives with the
platform (this public mirror keeps the lint/test gate).

## License

MIT — see [LICENSE](LICENSE). © André Yvan Kanmegne Tabouguie
