# LLM Platform

> A provider-agnostic Python toolkit for orchestrating multimodal, tool-aware LLM workflows behind a single interface.

## Table of Contents
- [Overview](#overview)
- [Feature Highlights](#feature-highlights)
- [Architecture](#architecture)
- [Repository Layout](#repository-layout)
- [Getting Started](#getting-started)
- [Quickstart](#quickstart)
- [Decision models](#decision-models)
- [Core Concepts](#core-concepts)
- [Working with Files](#working-with-files)
- [Function and Tool Calling](#function-and-tool-calling)
- [Model Configuration](#model-configuration)
- [Extending the Platform](#extending-the-platform)
- [Development Workflow](#development-workflow)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

## Overview
LLM Platform streamlines application development across large language model providers. It wraps the quirks of each vendor SDK (OpenAI, Anthropic, Google Gemini, Kimi, DeepSeek, Grok, OpenRouter, OrcaRouter, WiroAI, Mistral, and more) behind a single Python surface. The platform keeps conversation state, negotiates function calls, normalises multimodal payloads, and exposes thoughtful defaults with escape hatches when direct SDK access is required.

Use it to:
- Prototype and ship LLM-backed product features without committing to a single provider.
- Mix text, structured data, images, audio, and tool execution inside one conversation loop.
- Maintain observability over model usage, token consumption, and tool outputs.
- Onboard new providers quickly by implementing a thin adapter.

## Feature Highlights
- **Unified API handler** – One entry point (`APIHandler`) for synchronous and asynchronous requests across vendors.
- **Stateful conversations** – Built-in conversation objects persist history, usage metrics, and tool exchange metadata.
- **Function/tool calling** – Invoke Python callables or custom `BaseTool` implementations from any provider that supports tool use.
- **Multimodal requests** – Attach text, PDFs, spreadsheets, images, audio, or video in a single prompt.
- **Model catalog** – YAML-driven registry describes pricing, capabilities, and adapter routing for every model.
- **Provider extensibility** – Drop in new adapters without touching the core request flow.

## Architecture
At runtime the platform composes a façade (`core.APIHandler`) with provider-specific adapters and shared services:

```
+--------------+        +-----------------+        +-------------------+
| Client Code  | -----> | core.APIHandler | -----> | adapters.*        |
+--------------+        +-----------------+        |  (provider SDKs)  |
        |                        |                 +-------------------+
        |                        v                         |
        |                services.conversation             v
        |                        |                 External Provider APIs
        v                        v
 services.files         helpers.model_config
        |
        v
      tools
```

- **core/** – Request orchestration, conversation bookkeeping, token counting, synchronous/async entry points.
- **adapters/** – Provider shims translating between platform message formats and vendor SDKs.
- **services/** – Conversation models plus file ingestion layers that unify text, document, and media handling.
- **helpers/** – Model catalog loader and helper utilities.
- **tools/** – `BaseTool` abstractions and off-the-shelf automations callable from any conversation.

## Repository Layout
```
llm_platform/
├── core/                 # API handler and request orchestration
├── adapters/             # Provider integrations (OpenAI, Anthropic, Google, ...)
├── services/             # Conversation state, message & file primitives
├── tools/                # Built-in automation helpers and schemas
├── helpers/              # ModelConfig and shared helpers
├── docs/                 # Deep dives on subsystems
├── documentation/        # Blueprint and architecture reference material
├── models_config.yaml    # Canonical model registry
├── requirements.txt      # Runtime dependencies
└── README.md             # You are here
```

## Getting Started
### Prerequisites
- Python 3.10+
- Virtual environment recommended (`python -m venv .venv && source .venv/bin/activate`)
- Provider credentials for the services you intend to call

### Installation
```bash
git clone https://github.com/analyst20172018/llm_platform
cd llm_platform
pip install -r requirements.txt
```

### Environment Variables
Populate a `.env` file (or export variables in your shell) with the provider credentials you plan to use:
```
OPENAI_API_KEY=...
OPENAI_ORGANIZATION_ID=...  # Optional
OPENAI_PROJECT_ID=...  # Optional
ANTHROPIC_API_KEY=...
GOOGLE_GEMINI_API_KEY=...
TYPESAFE_API_KEY=...
DEEPSEEK_API_KEY=...
XAI_API_KEY=...
OPENROUTER_API_KEY=...
ORCAROUTER_API_KEY=...
VENICE_API_KEY=...
WIRO_API_KEY=...
WIRO_API_SECRET=...  # Optional; required for signature-auth projects
WIRO_API_BASE_URL=...  # Optional API endpoint override
MISTRAL_API_KEY=...
MOONSHOT_API_KEY=...
```
Only the keys for providers you call are required at runtime.

Venice uses the existing OpenAI SDK with `VENICE_API_KEY`. Select
`qwen-3-8-27b` or `abliterated-model-large-v2` in `APIHandler.request` or
`request_async`. The latter is an alias for Venice's official
`abliteration-abliterated-model-large-v2` ID, which is also accepted.
Both support local tools and structured output; Qwen also accepts image/video
inputs. Venice-specific options go in
`additional_parameters={"venice_parameters": {...}}`. By default, the adapter
disables Venice's additional system prompt and uses your conversation's prompt.

## Quickstart
```python
from llm_platform.core.llm_handler import APIHandler

handler = APIHandler(system_prompt="You are a helpful assistant.")

result = handler.request(
    model="gpt-4o",
    prompt="Summarise the key takeaways from the latest quarterly report in three bullet points.",
    additional_parameters={"temperature": 0.2},
)

print(result.content)
```

### Decision models

`APIHandler.decide()` and `await APIHandler.decide_async()` evaluate named questions against input supplied for that call. Use `gpt-6-luna` (OpenAI), `gemini-decision-2` (Google), or `jev-latest` (TypeSafe). Each supports yes/no probabilities, choices, and rubric scores. The decision result is independent of the handler's chat history.

```python
from llm_platform.core.llm_handler import APIHandler
from llm_platform.decisions import ChoiceQuestion, NoulQuestion

result = APIHandler().decide(
    model="gpt-6-luna",
    input={"ticket": "My card was charged twice."},
    questions={
        "duplicate": NoulQuestion(instructions="Does the customer report a duplicate charge?"),
        "queue": ChoiceQuestion(
            instructions="Which team should handle this ticket?",
            criteria={"billing": "Charges and refunds", "support": "Product issues"},
        ),
    },
)
queue = result.answers["queue"]
if queue.type == "choice":
    print(queue.choice, queue.probabilities)
elif queue.type == "refusal":
    print("Queue decision declined")
```

Read a yes/no answer's `.noul` for the probability of yes. A score answer carries a fractional `.score`, per-level probabilities, and a `.legend` keyed by integer level. Confidence is provider-reported and may be absent. Token counts are available in `result.usage`.

Gemini Decision 2 can return `noul` values from 0 to 1 inclusive. Its `score` confidence reflects how closely the predicted levels cluster around the score. [Recalibrate existing thresholds](https://aistudio.google.com/docs/decisions-api#calibration-migration) on labeled examples when switching models.

Pass local attachments with `files=[...]`. Set `input=None` for a files-only request. All three support text files and images. Google also accepts local PDFs, audio, and video. Jev supports `BoxQuestion` for locating an object in a PNG or JPEG. List models for a decision picker with `handler.model_config.models(operation="decision")`.

### Switching models mid-conversation
```python
handler.request(
    model="claude-3-5-sonnet-latest",
    prompt="Great. Now draft a follow-up email in a confident tone.",
)

handler.request(
    model="gemini-2.0-pro",
    prompt="Translate that email into Spanish and cite your sources if you used any.",
)
```
Conversation history is preserved and normalised automatically, even as providers change.

## Core Concepts
- **`APIHandler`** – Central façade. Handles request routing, adapter initialisation, and token accounting. Supports sync (`request`) and async (`request_async`) flows.
- **`Conversation`** – Stores message history, usage statistics, and tool exchanges. Automatically updated after each request.
- **`Message`** – Represents user or assistant turns (text, tool calls, structured metadata) within a conversation.
- **`BaseFile` & subclasses** – Canonical file wrappers (`TextDocumentFile`, `PDFDocumentFile`, `ExcelDocumentFile`, `ImageFile`, `AudioFile`, `VideoFile`) used to send multimodal inputs.
- **`BaseTool`** – Pydantic-backed abstraction for function calling across providers. Return values propagate back into the conversation.
- **`ModelConfig`** – Loads `models_config.yaml` to expose provider metadata, default parameters, pricing hints, and adapter routing.

## Working with Files
Attach files using the high-level constructors in `llm_platform.services.files`:
```python
from pathlib import Path
from llm_platform.services.files import PDFDocumentFile, ImageFile

report = PDFDocumentFile.from_path(Path("reports/q4.pdf"))
diagram = ImageFile.from_path(Path("assets/architecture.png"))

reply = handler.request(
    model="gpt-4o",
    prompt="Summarise the PDF and describe the architecture diagram.",
    files=[report, diagram],
)

print(reply.content)
for attachment in reply.files:
    print(f"Attachment returned: {attachment.name} ({attachment.extension})")
```
Files are automatically converted to the provider-specific payload format (base64, binary uploads, etc.) by the active adapter.

## Function and Tool Calling
```python
from llm_platform.tools.base import BaseTool
from pydantic import BaseModel, Field

class WeatherTool(BaseTool):
    class InputModel(BaseModel):
        city: str = Field(description="City name")
        units: str = Field(description="Measurement system", default="metric")

    def __call__(self, city: str, units: str = "metric") -> dict:
        forecast = fetch_forecast(city, units)  # your implementation
        return {"forecast": forecast}

response = handler.request(
    model="claude-3-5-sonnet-latest",
    prompt="Check the weather in Berlin and let me know if I need an umbrella.",
    functions=[WeatherTool()],
)
```
Adapters translate tool schemas and invocations for each provider (OpenAI tool calls, Anthropic tool use, Gemini function calling, etc.). Tool outputs are appended to the conversation and optionally streamed through `tool_output_callback`.

## Model Configuration
`models_config.yaml` contains the canonical registry of supported models. Each entry defines:
- Adapter name (routes to an adapter inside `adapters/`).
- Modalities and features (tool calling, vision, audio, web search, reasoning budget, etc.).
- Pricing and metadata useful for observability dashboards.

Override or extend the catalog by editing the YAML file or supplying environment-specific overlays. `ModelConfig` exposes helper methods to query models, resolve adapters, and fetch defaults.

### OpenAI Pro mode and parallel agents

OpenAI requests cannot combine `reasoning_mode="pro"` with `agent_count > 0`.
Use Standard mode with parallel agents, or Pro mode with zero or omitted agents:

| Reasoning mode | Agent count | Valid configuration |
| --- | --- | --- |
| `pro` | `0` or omitted | Pro, single agent |
| `standard` or omitted | `2` or `3` | Standard, parallel agents |

The check uses normalized settings: `{"reasoning": {"mode": "pro"}}` is
equivalent to `{"reasoning_mode": "pro"}`, and string counts such as `"3"`
are supported. Omitting the mode retains the existing Standard default. Both
settings remain in the catalog; maximum reasoning effort, high verbosity, and
web search remain available with either valid configuration. Other providers'
`agent_count` settings are unaffected.

An incompatible request raises `llm_platform.exceptions.RequestValidationError`,
a `ValueError` subclass, with `code="incompatible_parameters"` and
`parameters=("reasoning.mode", "agent_count")`. Its message is:

> Pro reasoning mode cannot be combined with parallel agents. Select Standard mode to use parallel agents, or set agent_count to 0 to keep Pro mode.

Validation runs before any provider request or conversation change in `request`,
`request_async`, `request_llm`, and `request_llm_async`, including function-calling
paths. Rejection preserves messages, usage, and continuation checkpoints. The
library does not change settings, retry with alternatives, or substitute a model.
The exception contains only the safe message, code, and parameter names, without
credentials, prompts, attachment contents, or conversation history.

```python
from llm_platform.exceptions import RequestValidationError

try:
    result = handler.request(
        model="gpt-6-astra",
        prompt="Compare the alternatives.",
        additional_parameters={"reasoning_mode": "pro", "agent_count": "3"},
    )
except RequestValidationError as error:
    print(error.code, error.parameters)
    print(str(error))  # Display this explanation in the calling application's UI.
```

Applications should catch `RequestValidationError` before their generic exception
handler to distinguish configuration errors from provider or transport failures.
LuminaAI needs a separate integration change to display this message; its current
generic exception handling would otherwise continue hiding the explanation.

## Extending the Platform
### Adding a New Provider
1. Create `adapters/<provider>_adapter.py` by subclassing `AdapterBase`.
2. Implement the required interface (`request`, `request_async`, optional helpers for images/voice).
3. Add your models to `models_config.yaml` with `adapter_name` pointing to the new adapter.
4. Document required environment variables in the README and `.env`.

### Adding Tools
- Derive from `BaseTool` and provide a Pydantic `InputModel`.
- Implement `__call__` or `__async_call__` to perform the action.
- Register the tool by passing instances into `APIHandler.request()` / `request_async()`.

### Custom Conversation Storage
`services.conversation.Conversation` stores messages in memory by default. To persist history elsewhere, subclass it and inject your implementation into `APIHandler` or wrap the handler with your own repository layer.

## Development Workflow
- Clone the repository and install dependencies inside a virtual environment.
- Run your preferred formatter/linters (the project targets idiomatic Python with type hints).
- Add or update tests (pytest is recommended; test suite layout forthcoming).
- Before committing, ensure `models_config.yaml` and any documentation reflect new adapters, tools, or configuration switches.

## Documentation
- `docs/technical_documentation.md` – System roadmap and architectural reference.
- `AGENTS.md` – Guidance on conversational agent behaviours and templates.

## Contributing
Issues and pull requests are welcome. Please open a discussion for significant design changes to align on adapter interfaces, configuration format, and dependency impacts before implementing.

## License
License information forthcoming.
