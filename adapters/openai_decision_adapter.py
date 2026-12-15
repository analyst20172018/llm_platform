"""Translate the platform's decision questions to OpenAI's Decisions API."""

import json
from functools import cached_property

from llm_platform.decisions import (
    ChoiceAnswer, DecisionInput, DecisionQuestion, DecisionResult, NoulAnswer,
    RefusalAnswer, ScoreAnswer,
)
from llm_platform.exceptions import RequestValidationError
from llm_platform.services.files import BaseFile, ImageFile, TextDocumentFile

from .decision_adapter import DecisionAdapter
from .openai_common import openai_client_options


class OpenAIDecisionAdapter(DecisionAdapter):
    def _build_client(self):
        from openai import OpenAI

        return OpenAI(**openai_client_options())

    @cached_property
    def async_client(self):
        from openai import AsyncOpenAI

        return AsyncOpenAI(**openai_client_options())

    @staticmethod
    def _input(evidence: DecisionInput, files: list[BaseFile]):
        if isinstance(evidence, str) and not files:
            return evidence

        parts = []
        if isinstance(evidence, str):
            parts.append({"type": "input_text", "text": evidence})
        elif isinstance(evidence, list) and not all(isinstance(item, dict) for item in evidence):
            # Native input_json accepts only objects and arrays of objects at its root.
            parts.append({"type": "input_text", "text": json.dumps(evidence, ensure_ascii=False, allow_nan=False)})
        elif evidence is not None:
            parts.append({"type": "input_json", "data": evidence})

        for file in files:
            if isinstance(file, TextDocumentFile):
                parts.append({"type": "input_text", "text": file.text})
            elif isinstance(file, ImageFile):
                parts.append({"type": "input_image", "image_url": f"data:{file.mime_type};base64,{file.base64}"})
            else:
                raise RequestValidationError(
                    "OpenAI Decisions accepts text documents and image attachments.",
                    code="unsupported_input", parameters=("files",),
                )
        return [{"role": "user", "content": parts}]

    @staticmethod
    def _question(name: str, question: DecisionQuestion) -> dict:
        if not name or len(name) > 1_048_576:
            raise RequestValidationError(
                "OpenAI decision question names must contain 1 to 1,048,576 characters.",
                code="invalid_questions", parameters=("questions",),
            )
        item = {"name": name, "instructions": question.instructions}
        if question.type == "noul":
            instructions = [question.instructions]
            if question.true_description is not None:
                instructions.append(f"True: {question.true_description}")
            if question.false_description is not None:
                instructions.append(f"False: {question.false_description}")
            return {**item, "type": "predicate", "instructions": "\n".join(instructions)}
        if question.type == "choice":
            if not 2 <= len(question.criteria) <= 255:
                raise RequestValidationError(
                    "OpenAI Decisions requires 2 to 255 choices per choice question.",
                    code="invalid_questions", parameters=("questions",),
                )
            choices = [{"value": label, "description": text} for label, text in question.criteria.items()]
            return {**item, "type": "choice", "choices": choices}
        if question.type == "score":
            if not 2 <= len(question.criteria) <= 10:
                raise RequestValidationError(
                    "OpenAI Decisions requires 2 to 10 ordered levels per score question.",
                    code="invalid_questions", parameters=("questions",),
                )
            return {**item, "type": "score", "levels": [{"label": label} for label in question.criteria]}
        raise RequestValidationError(
            "OpenAI Decisions supports noul, choice, and score questions.",
            code="unsupported_question_type", parameters=("questions",),
        )

    def _payload(self, model, input, questions, files) -> dict:
        if not 1 <= len(questions) <= 400:
            raise RequestValidationError(
                "OpenAI Decisions requires 1 to 400 questions per request.",
                code="invalid_questions", parameters=("questions",),
            )
        return {
            "model": model,
            "input": self._input(input, files),
            "questions": [self._question(name, question) for name, question in questions.items()],
        }

    @staticmethod
    def _result(response) -> DecisionResult:
        answers = {}
        for item in response.answers:
            if item.name in answers or not item.name:
                raise ValueError("OpenAI Decisions returned a duplicate or missing answer name.")
            if item.type == "refusal":
                answer = RefusalAnswer()
            elif item.type == "predicate":
                answer = NoulAnswer(noul=item.probability)
            elif item.type == "choice":
                answer = ChoiceAnswer(
                    choice=item.choice,
                    confidence=item.confidence,
                    probabilities={p.value: p.probability for p in item.probabilities},
                )
            elif item.type == "score":
                answer = ScoreAnswer(
                    score=item.score,
                    confidence=item.confidence,
                    probabilities={p.value: p.probability for p in item.probabilities},
                    legend={p.value: p.label for p in item.probabilities},
                )
            else:
                raise ValueError("OpenAI Decisions returned an unknown answer type.")
            answers[item.name] = answer
        return DecisionResult(
            id=getattr(response, "id", None),
            model=response.model,
            answers=answers,
            usage=response.usage.model_dump(exclude_unset=True),
        )

    def decide(
        self, model: str, input: DecisionInput, questions: dict[str, DecisionQuestion], files: list[BaseFile],
    ) -> DecisionResult:
        payload = self._payload(model, input, questions, files)
        return self._result(self.client.decisions.create(**payload))

    async def decide_async(
        self, model: str, input: DecisionInput, questions: dict[str, DecisionQuestion], files: list[BaseFile],
    ) -> DecisionResult:
        payload = self._payload(model, input, questions, files)
        response = await self.async_client.decisions.create(**payload)
        return self._result(response)
