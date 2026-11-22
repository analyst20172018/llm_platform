"""Jev requests through the real TypeSafe SDK with offline HTTP transports."""

import asyncio
from copy import deepcopy
from email import policy
from email.parser import BytesParser
import json

import httpx2
from PIL import Image
import pytest
import typesafe_sdk

from llm_platform.adapters.typesafe_decision_adapter import TypeSafeDecisionAdapter
from llm_platform.core.llm_handler import APIHandler
from llm_platform.decisions import BoxQuestion, ChoiceQuestion, DecisionResult, NoulQuestion, ScoreQuestion
from llm_platform.exceptions import RequestValidationError
from llm_platform.services.files import ImageFile, PDFDocumentFile, TextDocumentFile


@pytest.mark.parametrize("asynchronous", [False, True])
def test_jev_structured_state_and_typed_answers(asynchronous):
    state = [{"ticket": {"refund": True}}, None]
    original = deepcopy(state)
    questions = {
        "refund": NoulQuestion(instructions="Was a refund requested?", true_description="Explicit request"),
        "department": ChoiceQuestion(instructions="Which team?", criteria={"sales": "Sales", "help": "Support"}),
        "priority": ScoreQuestion(instructions="How urgent?", criteria=["low", "high"]),
    }

    def respond(request):
        assert request.url.path == "/v1/systemone"
        assert "TypeSafe-Danger-Zone-Images" not in request.headers
        body = json.loads(request.content)
        assert body["model"] == "jev-latest"
        assert body["state"] == original
        assert body["questions"] == {
            "refund": {"type": "noul", "instructions": "Was a refund requested?", "criteria": {"true": "Explicit request"}},
            "department": {"type": "choice", "instructions": "Which team?", "criteria": {"sales": "Sales", "help": "Support"}},
            "priority": {"type": "score", "instructions": "How urgent?", "criteria": ["low", "high"]},
        }
        return httpx2.Response(200, json={
            "model": "jev-1.14.0",
            "answers": {
                "refund": {"type": "noul", "noul": 0.9},
                "department": {"type": "choice", "choice": "help", "probabilities": {"sales": 0.1, "help": 0.9},
                               "confidence": 0.8},
                "priority": {"type": "score", "score": 0.75, "probabilities": {"0": 0.25, "1": 0.75},
                             "legend": {"0": "low", "1": "high"}, "confidence": 0.5},
            },
            "usage": {"input_tokens": 40, "output_tokens": 9},
        })

    handler = APIHandler()
    adapter = handler.get_adapter("jev-latest", operation="decision")
    options = dict(api_key="test-key", compression=False, transport=httpx2.MockTransport(respond))
    if asynchronous:
        async def run():
            async with typesafe_sdk.AsyncTypeSafeClient(**options) as client:
                adapter.async_client = client
                return await handler.decide_async("jev-latest", state, questions)

        result = asyncio.run(run())
    else:
        with typesafe_sdk.TypeSafeClient(**options) as client:
            adapter.client = client
            result = handler.decide("jev-latest", state, questions)

    assert state == original
    assert isinstance(result, DecisionResult)
    assert result.model == "jev-1.14.0"
    assert result.answers["refund"].noul == 0.9
    assert result.answers["refund"].confidence is None
    assert result.answers["department"].choice == "help"
    assert result.answers["priority"].probabilities == {0: 0.25, 1: 0.75}
    assert result.answers["priority"].legend == {0: "low", 1: "high"}
    assert result.usage["output_tokens"] == 9


def test_jev_sends_an_image_and_reads_box_with_nullable_confidence():
    photo = ImageFile.from_pil_image(Image.new("RGB", (4, 4)), "photo.png")
    note = TextDocumentFile("Look for the tag", "note.txt")

    def respond(request):
        assert request.headers["TypeSafe-Danger-Zone-Images"] == "true"
        header = f'Content-Type: {request.headers["content-type"]}\r\n\r\n'.encode()
        message = BytesParser(policy=policy.default).parsebytes(header + request.content)
        parts = {
            part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()
        }
        body = json.loads(parts["request"])
        image, text = body["state"]["files"]
        assert "input" not in body["state"]
        assert image["name"] == "photo.png"
        assert text == {"name": "note.txt", "text": "Look for the tag"}
        asset = body["assets"][image["image"]]
        assert parts[asset["part"]] == photo.data
        assert body["questions"] == {"tag": {"type": "box", "instructions": "Where is the tag?"}}
        return httpx2.Response(200, json={
            "model": "jev-1.14.0",
            "answers": {"tag": {"type": "box", "box": {"top": 0.1, "left": 0.2, "right": 0.5, "bottom": 0.7},
                                "confidence": None}},
            "usage": {"input_tokens": 28, "output_tokens": 3},
        })

    adapter = TypeSafeDecisionAdapter()
    with typesafe_sdk.TypeSafeClient(
        api_key="test-key", transport=httpx2.MockTransport(respond), compression=False
    ) as client:
        adapter.client = client
        result = adapter.decide("jev-latest", None, {"tag": BoxQuestion(instructions="Where is the tag?")}, [photo, note])
    assert result.answers["tag"].box.left == 0.2
    assert result.answers["tag"].confidence is None


@pytest.mark.parametrize("file", [
    PDFDocumentFile(b"pdf", "file.pdf"),
    ImageFile.from_pil_image(Image.new("RGB", (1, 1)), "file.gif"),
])
def test_unsupported_jev_file_is_rejected_before_client_construction(file):
    with pytest.raises(RequestValidationError, match="text, PNG, or JPEG"):
        TypeSafeDecisionAdapter().decide("jev-latest", None, {"q": NoulQuestion(instructions="Is it blue?")}, [file])


def test_jev_box_requires_an_image_before_client_construction():
    with pytest.raises(RequestValidationError, match="image attachment"):
        TypeSafeDecisionAdapter().decide("jev-latest", "receipt", {"q": BoxQuestion(instructions="Locate the total")}, [])
