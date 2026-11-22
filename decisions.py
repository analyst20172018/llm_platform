"""Question and answer types for a single evaluation of explicit input."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

from llm_platform.exceptions import RequestValidationError


DecisionInput = str | dict[str, JsonValue] | list[JsonValue] | None
Probability = Annotated[float, Field(ge=0, le=1)]
NonBlank = Annotated[str, Field(min_length=1, pattern=r"\S")]


class _Question(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")
    instructions: NonBlank


class NoulQuestion(_Question):
    """Estimate the probability that a condition holds."""

    type: Literal["noul"] = "noul"
    true_description: str | None = None
    false_description: str | None = None


class ChoiceQuestion(_Question):
    type: Literal["choice"] = "choice"
    criteria: dict[NonBlank, str] = Field(min_length=1)


class ScoreQuestion(_Question):
    """Rubric descriptions in ascending order, starting at level zero."""

    type: Literal["score"] = "score"
    criteria: list[NonBlank] = Field(min_length=1)


class BoxQuestion(_Question):
    type: Literal["box"] = "box"


DecisionQuestion = Annotated[
    NoulQuestion | ChoiceQuestion | ScoreQuestion | BoxQuestion, Field(discriminator="type")
]


class NoulAnswer(BaseModel):
    type: Literal["noul"] = "noul"
    noul: Probability
    confidence: Probability | None = None


class ChoiceAnswer(BaseModel):
    type: Literal["choice"] = "choice"
    choice: str
    probabilities: dict[str, Probability]
    confidence: Probability


class ScoreAnswer(BaseModel):
    type: Literal["score"] = "score"
    score: float = Field(allow_inf_nan=False)
    probabilities: dict[int, Probability]
    legend: dict[int, str]
    confidence: Probability


class BoundingBox(BaseModel):
    top: Probability
    bottom: Probability
    left: Probability
    right: Probability


class BoxAnswer(BaseModel):
    type: Literal["box"] = "box"
    box: BoundingBox
    confidence: Probability | None


class RefusalAnswer(BaseModel):
    type: Literal["refusal"] = "refusal"
    reason: str | None = None


DecisionAnswer = Annotated[
    NoulAnswer | ChoiceAnswer | ScoreAnswer | BoxAnswer | RefusalAnswer,
    Field(discriminator="type"),
]


class DecisionResult(BaseModel):
    model: str
    answers: dict[str, DecisionAnswer]
    usage: dict[str, Any]
    id: str | None = None

    def check_answers(self, questions: dict[str, DecisionQuestion]) -> None:
        """A missing, extra or mistyped answer is a provider response error."""
        if self.answers.keys() != questions.keys():
            raise ValueError("Decision response answer IDs differ from the requested question IDs.")
        for name, question in questions.items():
            answer = self.answers[name]
            if answer.type == "refusal":
                continue
            if answer.type != question.type:
                raise ValueError("Decision response answer type differs from its question type.")
            if isinstance(answer, ChoiceAnswer) and isinstance(question, ChoiceQuestion):
                if answer.choice not in question.criteria or answer.probabilities.keys() != question.criteria.keys():
                    raise ValueError("Decision response choices differ from the requested options.")
            if isinstance(answer, ScoreAnswer) and isinstance(question, ScoreQuestion):
                levels = set(range(len(question.criteria)))
                if (answer.probabilities.keys() != levels or answer.legend.keys() != levels
                        or not 0 <= answer.score <= len(levels) - 1):
                    raise ValueError("Decision response score or levels are outside the requested rubric.")


_answer = TypeAdapter(DecisionAnswer)
_questions = TypeAdapter(Annotated[dict[NonBlank, DecisionQuestion], Field(min_length=1)])
_input = TypeAdapter(DecisionInput, config=ConfigDict(allow_inf_nan=False))


def parse_answer(data: dict) -> DecisionAnswer:
    return _answer.validate_python(data)


def validate_questions(questions: dict[str, DecisionQuestion], supported: list[str]) -> dict[str, DecisionQuestion]:
    try:
        parsed = _questions.validate_python(questions, strict=True)
    except ValidationError:
        raise RequestValidationError(
            "Supply named decision questions with valid instructions and criteria.",
            code="invalid_questions", parameters=("questions",),
        ) from None
    if any(question.type not in supported for question in parsed.values()):
        raise RequestValidationError(
            "This model supports these decision question types: " + ", ".join(supported) + ".",
            code="unsupported_question_type", parameters=("questions",),
        )
    return parsed


def validate_input(value: DecisionInput, has_files: bool) -> DecisionInput:
    if (value is None or isinstance(value, str) and not value.strip()) and not has_files:
        raise RequestValidationError(
            "Supply decision input or at least one attachment.",
            code="missing_input", parameters=("input", "files"),
        )
    try:
        return _input.validate_python(value, strict=True)
    except ValidationError:
        raise RequestValidationError(
            "Decision input must be text, a JSON object or a JSON array.",
            code="invalid_input", parameters=("input",),
        ) from None
