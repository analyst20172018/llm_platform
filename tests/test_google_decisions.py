"""Exercise the Google Decisions SDK request and response without network I/O."""

import asyncio
import json

import httpx
import pytest
from google import genai

from llm_platform.adapters import google_decision_adapter
from llm_platform.adapters.google_decision_adapter import GoogleDecisionAdapter
from llm_platform.core.llm_handler import APIHandler
from llm_platform.decisions import ChoiceQuestion, NoulQuestion, RefusalAnswer, ScoreQuestion
from llm_platform.exceptions import RequestValidationError
from llm_platform.services.files import AudioFile, ImageFile, PDFDocumentFile, TextDocumentFile, VideoFile


MODEL = "gemini-decision-2"
CHECK = NoulQuestion(instructions="Is an item damaged?")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_google_decision_sdk_wire_round_trip(monkeypatch, asynchronous):
    handler = APIHandler(system_prompt="Chat-only instructions")
    adapter = handler.get_adapter(MODEL, operation="decision")
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "offline-test")
    client = adapter.client
    captured = []
    questions = {
        "damaged": NoulQuestion(instructions=CHECK.instructions, false_description="The item is intact."),
        "route": ChoiceQuestion(instructions="Select a route.", criteria={"billing": "", "shipping": ""}),
        "severity": ScoreQuestion(instructions="Rate the damage.", criteria=["Minor", "Major"]),
    }

    def respond(**kwargs):
        req = kwargs["request"]
        assert req.method == "POST"
        assert req.url.path == "/v1beta/decisions"
        captured.append(json.loads(req.content))
        return httpx.Response(200, request=req, json={
            "answers": {
                "damaged": {"type": "noul", "noul": 0.004, "confidence": 0.996},
                "route": {"type": "choice", "choice": "shipping", "confidence": 0.9,
                          "probabilities": {"billing": 0.1, "shipping": 0.9}},
                "severity": {"type": "score", "score": 0.25, "confidence": 0.62,
                             "probabilities": {"0": 0.75, "1": 0.25}, "legend": {"0": "Minor", "1": "Major"}},
            },
            "usage": {"total_input_tokens": 17, "total_output_tokens": 0, "total_tokens": 17,
                      "input_tokens_by_modality": [{"modality": "text", "tokens": 7}]},
        })

    async def respond_async(**kwargs):
        return respond(**kwargs)

    data = [{"type": "text", "text": "ordinary JSON data"}]
    files = [TextDocumentFile("Evidence", "receipt.txt"), ImageFile(b"image", "item.png"),
             PDFDocumentFile(b"pdf", "receipt.pdf"), AudioFile(b"audio", "sound.mp3"),
             VideoFile(b"video", "clip.mp4")]
    if asynchronous:
        monkeypatch.setattr(client.aio.decisions, "do_request_async", respond_async)
        result = asyncio.run(handler.decide_async(MODEL, data, questions, files=files))
    else:
        monkeypatch.setattr(client.decisions, "do_request", respond)
        result = handler.decide(MODEL, data, questions, files=files)

    [body] = captured
    assert body["model"] == MODEL
    assert body["questions"] == {
        "damaged": {"type": "noul", "instructions": CHECK.instructions,
                    "criteria": {"false_description": "The item is intact."}},
        "route": {"type": "choice", "instructions": "Select a route.", "criteria": {"billing": "", "shipping": ""}},
        "severity": {"type": "score", "instructions": "Rate the damage.", "criteria": ["Minor", "Major"]},
    }
    blocks = body["input"]
    assert json.loads(blocks[0]["text"]) == data
    assert blocks[1] == {"type": "text", "text": '\n<document name="receipt.txt">Evidence</document>'}
    for block, file, kind in zip(blocks[2:], files[1:], ("image", "document", "audio", "video"), strict=True):
        assert block == {"type": kind, "data": file.base64, "mime_type": file.mime_type}
    assert result.model == MODEL
    assert result.answers["damaged"].noul == 0.004
    assert result.answers["damaged"].confidence == 0.996
    assert result.answers["route"].probabilities == {"billing": 0.1, "shipping": 0.9}
    assert result.answers["severity"].score == 0.25
    assert result.answers["severity"].confidence == 0.62
    assert result.answers["severity"].legend == {0: "Minor", 1: "Major"}
    assert result.usage == {"input_tokens": 17, "output_tokens": 0, "total_tokens": 17,
                            "input_tokens_by_modality": [{"modality": "text", "tokens": 7}]}
    assert set(body) == {"input", "questions", "model"}
    assert handler.the_conversation.messages == []
    client.close()
    asyncio.run(client.aio.aclose())


def test_blocked_input_returns_refusal_for_each_question(monkeypatch):
    adapter = GoogleDecisionAdapter()
    client = genai.Client(api_key="offline-test")
    adapter.client = client

    def respond(**kwargs):
        request = kwargs["request"]
        assert json.loads(request.content)["input"] == "Ticket"
        return httpx.Response(200, request=request, json={
            "prompt_feedback": {"block_reason": "safety", "block_reason_message": "Blocked input"},
        })

    monkeypatch.setattr(client.decisions, "do_request", respond)
    result = adapter.decide(MODEL, "Ticket", {"one": CHECK, "two": CHECK}, [])
    assert result.answers == {key: RefusalAnswer(reason="safety: Blocked input") for key in ["one", "two"]}
    assert result.usage == {}
    client.close()
    asyncio.run(client.aio.aclose())


@pytest.mark.parametrize("feedback", [{}, {"block_reason_message": "Information"}, {"block_reason": "safety"}])
def test_prompt_feedback_cannot_hide_a_partial_answer(feedback):
    questions = {"one": CHECK, "two": CHECK}
    response = {"answers": {"one": {"type": "noul", "noul": 0.1, "confidence": 0.9}},
                "prompt_feedback": feedback}
    result = GoogleDecisionAdapter()._result(MODEL, response, questions)
    assert result.answers["one"].noul == 0.1
    with pytest.raises(ValueError, match="answer IDs"):
        result.check_answers(questions)


@pytest.mark.parametrize("questions", [
    {"invalid key": CHECK}, {"é": CHECK}, {"x" * 65: CHECK},
    {str(i): CHECK for i in range(1001)},
    {"route": ChoiceQuestion(instructions="Route?", criteria={"one": "", "a\u00a0b": ""})},
    {"route": ChoiceQuestion(instructions="Route?", criteria={str(i): "" for i in range(256)})},
    {"score": ScoreQuestion(instructions="Rate?", criteria=[str(i) for i in range(256)])},
])
def test_invalid_google_question_fails_before_client(questions):
    with pytest.raises(RequestValidationError, match="Google"):
        GoogleDecisionAdapter().decide(MODEL, "Ticket", questions, [])


def test_google_files_only_and_inline_attachment_limits(monkeypatch):
    adapter = GoogleDecisionAdapter()
    photo = ImageFile(b"photo", "photo.png")
    assert adapter._request(MODEL, None, {"check": CHECK}, [photo])["input"] == [
        {"type": "image", "data": photo.base64, "mime_type": "image/png"}]
    recording = AudioFile(b"audio", "recording.webm")
    assert adapter._request(MODEL, None, {"check": CHECK}, [recording])["input"][0]["mime_type"] == "audio/webm"
    with pytest.raises(RequestValidationError, match="MIME"):
        adapter.decide(MODEL, None, {"check": CHECK}, [VideoFile(b"video", "clip.mkv")])
    monkeypatch.setattr(google_decision_adapter, "_MAX_PDF_BYTES", 2)
    with pytest.raises(RequestValidationError, match="50 MB"):
        adapter.decide(MODEL, None, {"check": CHECK}, [PDFDocumentFile(b"pdf")])
    monkeypatch.setattr(google_decision_adapter, "_MAX_REQUEST_BYTES", 4)
    with pytest.raises(RequestValidationError, match="100 MB"):
        adapter.decide(MODEL, None, {"check": CHECK}, [photo])
