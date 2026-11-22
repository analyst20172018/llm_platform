import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from llm_platform.core.llm_handler import APIHandler
from llm_platform.decisions import (
    BoxQuestion, ChoiceAnswer, ChoiceQuestion, DecisionResult, NoulAnswer, NoulQuestion,
    RefusalAnswer, ScoreAnswer, ScoreQuestion,
)
from llm_platform.exceptions import RequestValidationError
from llm_platform.services.conversation import Message
from llm_platform.services.files import AudioFile


MODELS = {
    "gpt-6-luna": "OpenAIDecisionAdapter",
    "gemini-decision-1": "GoogleDecisionAdapter",
    "jev-latest": "TypeSafeDecisionAdapter",
}
CHECK = {"urgent": NoulQuestion(instructions="Is it urgent?")}


def handler_with_history():
    handler = APIHandler(system_prompt="Prior chat instructions")
    handler.the_conversation.messages.append(Message("user", "Earlier chat evidence"))
    handler.the_conversation.checkpoint("openai", "gpt-6-luna", "previous-chat")
    return handler


def test_catalog_discovers_distinct_operations_and_lazily_resolves_all_adapters():
    handler = APIHandler()
    catalog = handler.model_config
    assert set(catalog.model_names(operation="decision")) == MODELS.keys()
    assert set(catalog.model_names()) & MODELS.keys() == {"gpt-6-luna"}
    groups = catalog.group_models_by_adapter(operation="decision")
    assert {m.name: group["adapter"] for group in groups for m in group["models"]} == MODELS
    for model, adapter_name in MODELS.items():
        adapter = handler.get_adapter(model, operation="decision")
        assert type(adapter).__name__ == adapter_name
        assert handler.get_adapter(model, operation="decision") is adapter
        assert "client" not in vars(adapter)
    assert type(handler.get_adapter("gpt-6-luna")).__name__ == "OpenAIAdapter"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("model,adapter_name", MODELS.items())
def test_facade_sends_only_explicit_evidence_and_leaves_chat_checkpoint_intact(model, adapter_name, asynchronous):
    handler = handler_with_history()
    prior = handler.the_conversation.save_to_json()
    result = DecisionResult(model=model, answers={"urgent": NoulAnswer(noul=0.1)}, usage={"input_tokens": 7})
    adapter = Mock()
    adapter.decide.return_value = result
    adapter.decide_async = AsyncMock(return_value=result)
    handler.adapters[adapter_name] = adapter
    evidence = {"ticket": ["delivery", "tomorrow"]}
    questions = {"urgent": {"type": "noul", "instructions": "Is it urgent?"}}
    if asynchronous:
        actual = asyncio.run(handler.decide_async(model, evidence, questions))
        adapter.decide_async.assert_awaited_once_with(model, evidence, CHECK, [])
    else:
        actual = handler.decide(model, evidence, questions)
        adapter.decide.assert_called_once_with(model, evidence, CHECK, [])
    assert actual is result
    assert handler.the_conversation.save_to_json() == prior


@pytest.mark.parametrize("method", ["request", "request_async", "request_llm", "request_llm_async"])
def test_chat_entry_points_reject_decision_only_models_before_mutation(method):
    handler = handler_with_history()
    prior = handler.the_conversation.save_to_json()
    args = ("jev-latest",) if "llm" in method else ("jev-latest", "question")
    with pytest.raises(RequestValidationError, match=r"Use decide\(\)") as caught:
        result = getattr(handler, method)(*args)
        if method.endswith("_async"):
            asyncio.run(result)
    assert caught.value.code == "unsupported_operation"
    assert handler.adapters == {}
    assert handler.the_conversation.save_to_json() == prior


@pytest.mark.parametrize("model,evidence,questions,files,code", [
    ("gpt-6.2-sol", "text", CHECK, [], "unsupported_operation"),
    ("jev-latest", None, CHECK, [], "missing_input"),
    ("gpt-6-luna", "text", {}, [], "invalid_questions"),
    ("gpt-6-luna", "text", {"q": {"type": "choice", "instructions": "pick"}}, [], "invalid_questions"),
    ("gpt-6-luna", "text", {" ": CHECK["urgent"]}, [], "invalid_questions"),
    ("gpt-6-luna", {"bad": float("inf")}, CHECK, [], "invalid_input"),
    ("gpt-6-luna", [object()], CHECK, [], "invalid_input"),
    ("gpt-6-luna", "text", {"q": BoxQuestion(instructions="Locate")}, [], "unsupported_question_type"),
    ("jev-latest", "text", CHECK, [AudioFile(b"data", "audio.mp3")], "unsupported_input"),
])
def test_invalid_decision_input_precedes_adapter_creation(model, evidence, questions, files, code):
    handler = handler_with_history()
    prior = handler.the_conversation.save_to_json()
    with pytest.raises(RequestValidationError) as caught:
        handler.decide(model, evidence, questions, files=files)
    assert caught.value.code == code
    assert not handler.adapters
    assert handler.the_conversation.save_to_json() == prior


def test_bad_provider_result_and_transport_errors_propagate_without_writing_history():
    handler = handler_with_history()
    prior = handler.the_conversation.save_to_json()
    adapter = handler.adapters["OpenAIDecisionAdapter"] = Mock()
    adapter.decide.return_value = DecisionResult(model="gpt-6-luna", answers={}, usage={})
    with pytest.raises(ValueError, match="answer IDs"):
        handler.decide("gpt-6-luna", {}, CHECK)
    adapter.decide.side_effect = TimeoutError("Provider timeout")
    with pytest.raises(TimeoutError):
        handler.decide("gpt-6-luna", [], CHECK)
    assert handler.the_conversation.save_to_json() == prior
    DecisionResult(model="gpt-6-luna", answers={"urgent": RefusalAnswer()}, usage={}).check_answers(CHECK)


@pytest.mark.parametrize("question,answer", [
    (NoulQuestion(instructions="Urgent?"),
     ChoiceAnswer(choice="yes", probabilities={"yes": 1.0}, confidence=1.0)),
    (ChoiceQuestion(instructions="Which team?", criteria={"sales": "", "support": ""}),
     ChoiceAnswer(choice="other", probabilities={"sales": 0.4, "support": 0.6}, confidence=0.6)),
    (ScoreQuestion(instructions="Rate impact", criteria=["low", "high"]),
     ScoreAnswer(score=2.0, legend={0: "low", 1: "high"}, probabilities={0: 0.1, 1: 0.9}, confidence=0.9)),
])
def test_response_must_match_question_type_and_allowed_values(question, answer):
    result = DecisionResult(model="test", answers={"q": answer}, usage={})
    with pytest.raises(ValueError, match="Decision response"):
        result.check_answers({"q": question})
