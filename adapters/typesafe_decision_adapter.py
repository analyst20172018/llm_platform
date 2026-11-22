"""TypeSafe's System One API for Jev decision models."""

from functools import cached_property

from llm_platform.adapters.decision_adapter import DecisionAdapter
from llm_platform.decisions import DecisionInput, DecisionQuestion, DecisionResult, NoulQuestion
from llm_platform.exceptions import RequestValidationError
from llm_platform.services.files import BaseFile, ImageFile, TextDocumentFile


def _wire_question(question: DecisionQuestion) -> dict:
    if not isinstance(question, NoulQuestion):
        return question.model_dump()

    payload = {"type": question.type, "instructions": question.instructions}
    descriptions = {"true": question.true_description, "false": question.false_description}
    criteria = {key: value for key, value in descriptions.items() if value is not None}
    if criteria:
        payload["criteria"] = criteria
    return payload


def _request_arguments(
    model: str, input: DecisionInput, questions: dict[str, DecisionQuestion], files: list[BaseFile]
) -> dict:
    from typesafe_sdk import Image

    attachments = []
    has_image = False
    for file in files:
        if isinstance(file, ImageFile) and file.mime_type in {"image/png", "image/jpeg"}:
            attachments.append({"name": file.name, "image": Image(file.data)})
            has_image = True
        elif isinstance(file, TextDocumentFile):
            attachments.append({"name": file.name, "text": file.text})
        else:
            raise RequestValidationError(
                "Jev attachments must be text, PNG, or JPEG files.",
                code="unsupported_decision_file", parameters=("files",),
            )

    if any(question.type == "box" for question in questions.values()) and not has_image:
        raise RequestValidationError(
            "Jev box questions require an image attachment.",
            code="missing_decision_image", parameters=("questions", "files"),
        )

    state = input
    if attachments:
        state = {"files": attachments}
        if input is not None:
            state["input"] = input

    arguments = {
        "model": model,
        "state": state,
        "questions": {name: _wire_question(question) for name, question in questions.items()},
        "response_model": DecisionResult,
    }
    if has_image:
        arguments["extra_headers"] = {"TypeSafe-Danger-Zone-Images": "true"}
    return arguments


class TypeSafeDecisionAdapter(DecisionAdapter):
    def _build_client(self):
        from typesafe_sdk import TypeSafeClient

        return TypeSafeClient()

    @cached_property
    def async_client(self):
        from typesafe_sdk import AsyncTypeSafeClient

        return AsyncTypeSafeClient()

    def decide(
        self, model: str, input: DecisionInput, questions: dict[str, DecisionQuestion], files: list[BaseFile]
    ) -> DecisionResult:
        arguments = _request_arguments(model, input, questions, files)
        return self.client.system_one(**arguments)

    async def decide_async(
        self, model: str, input: DecisionInput, questions: dict[str, DecisionQuestion], files: list[BaseFile]
    ) -> DecisionResult:
        arguments = _request_arguments(model, input, questions, files)
        return await self.async_client.system_one(**arguments)
