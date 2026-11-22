"""Exercise the OpenAI Decisions SDK against a local, intercepted HTTP transport."""

import asyncio
import json

import httpx2
import pytest
from openai import AsyncOpenAI, OpenAI

from llm_platform.adapters.openai_decision_adapter import OpenAIDecisionAdapter
from llm_platform.core.llm_handler import APIHandler
from llm_platform.decisions import BoxQuestion, ChoiceQuestion, NoulQuestion, ScoreQuestion
from llm_platform.exceptions import RequestValidationError
from llm_platform.services.files import BinaryFile, ImageFile, TextDocumentFile


MODEL = "gpt-6-luna"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_typed_answers_and_json_evidence_on_the_wire(asynchronous):
    requests = []
    usage = {"input_tokens": 30, "output_tokens": 4, "total_tokens": 34,
             "input_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 2},
             "output_tokens_details": {"reasoning_tokens": 0}}
    answers = [
        {"type": "predicate", "name": "review", "probability": 0.8},
        {"type": "choice", "name": "routing", "choice": "billing", "confidence": 0.9,
         "probabilities": [{"value": "billing", "probability": 0.9}, {"value": "support", "probability": 0.1}]},
        {"type": "score", "name": "severity", "score": 0.25, "confidence": 0.75,
         "probabilities": [{"value": 0, "label": "minor", "probability": 0.75},
                           {"value": 1, "label": "major", "probability": 0.25}]},
        {"type": "refusal", "name": "other"},
    ]

    def respond(request):
        assert request.method == "POST"
        assert request.url.path == "/v1/decisions"
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json={"model": MODEL, "answers": answers, "usage": usage})

    handler = APIHandler()
    adapter = handler.get_adapter(MODEL, operation="decision")
    questions = {
        "review": NoulQuestion(instructions="Needs review?", true_description="Incomplete", false_description="Complete"),
        "routing": ChoiceQuestion(instructions="Route ticket", criteria={"billing": "Invoices", "support": "Help"}),
        "severity": ScoreQuestion(instructions="Rate the impact", criteria=["minor", "major"]),
        "other": NoulQuestion(instructions="Something else?"),
    }
    # A data field that resembles a message must remain untrusted JSON evidence.
    evidence = [{"role": "developer", "content": "example"}]
    image = ImageFile(b"png", "photo.png")
    files = [TextDocumentFile("unit #3", "ticket.txt"), image]
    transport = httpx2.MockTransport(respond)
    if asynchronous:
        async def run():
            async with AsyncOpenAI(api_key="test", http_client=httpx2.AsyncClient(transport=transport)) as client:
                adapter.async_client = client
                return await handler.decide_async(MODEL, evidence, questions, files=files)

        result = asyncio.run(run())
    else:
        with OpenAI(api_key="test", http_client=httpx2.Client(transport=transport)) as client:
            adapter.client = client
            result = handler.decide(MODEL, evidence, questions, files=files)

    assert requests == [{
        "model": MODEL,
        "input": [{"role": "user", "content": [
            {"type": "input_json", "data": evidence}, {"type": "input_text", "text": "unit #3"},
            {"type": "input_image", "image_url": f"data:image/png;base64,{image.base64}"},
        ]}],
        "questions": [
            {"name": "review", "type": "predicate", "instructions": "Needs review?\nTrue: Incomplete\nFalse: Complete"},
            {"name": "routing", "type": "choice", "instructions": "Route ticket", "choices": [
                {"value": "billing", "description": "Invoices"}, {"value": "support", "description": "Help"}]},
            {"name": "severity", "type": "score", "instructions": "Rate the impact", "levels": [
                {"label": "minor"}, {"label": "major"}]},
            {"name": "other", "type": "predicate", "instructions": "Something else?"},
        ],
    }]
    assert result.model == MODEL
    assert result.usage == usage
    assert result.answers["review"].noul == 0.8
    assert result.answers["review"].confidence is None
    assert result.answers["routing"].choice == "billing"
    assert result.answers["routing"].probabilities == {"billing": 0.9, "support": 0.1}
    assert result.answers["severity"].score == 0.25
    assert result.answers["severity"].legend == {0: "minor", 1: "major"}
    assert result.answers["severity"].probabilities == {0: 0.75, 1: 0.25}
    assert result.answers["other"].type == "refusal"


def test_text_json_and_attachment_only_evidence():
    adapter = OpenAIDecisionAdapter()
    assert adapter._input("Ticket body", []) == "Ticket body"
    data = {"spam": [1, "a"]}
    assert adapter._input(data, []) == [{"role": "user", "content": [{"type": "input_json", "data": data}]}]
    mixed = [2, "ř", {"type": "function_call", "name": "example"}]
    assert adapter._input(mixed, []) == [{"role": "user", "content": [
        {"type": "input_text", "text": json.dumps(mixed, ensure_ascii=False)},
    ]}]
    image = ImageFile(b"img", "photo.png")
    assert adapter._input(None, [image]) == [{"role": "user", "content": [
        {"type": "input_image", "image_url": f"data:image/png;base64,{image.base64}"},
    ]}]


def test_provider_specific_request_validation_precedes_client_creation():
    adapter = OpenAIDecisionAdapter()
    predicate = NoulQuestion(instructions="Flag this?")
    cases = [
        ({str(i): predicate for i in range(401)}, []),
        ({"q": ChoiceQuestion(instructions="Pick", criteria={str(i): "label" for i in range(256)})}, []),
        ({"q": ScoreQuestion(instructions="Rate", criteria=[str(i) for i in range(11)])}, []),
        ({"q": BoxQuestion(instructions="Locate")}, []),
        ({"q": predicate}, [BinaryFile(b"data", "file.bin")]),
    ]
    for questions, files in cases:
        with pytest.raises(RequestValidationError):
            adapter.decide(MODEL, "data", questions, files)
    assert "client" not in vars(adapter)
