"""Stateless Gemini Decisions requests using the Google Gen AI SDK."""

import json
import re
import unicodedata

from llm_platform.decisions import (
    ChoiceQuestion, DecisionInput, DecisionQuestion, DecisionResult, NoulQuestion,
    RefusalAnswer, ScoreQuestion, parse_answer,
)
from llm_platform.exceptions import RequestValidationError
from llm_platform.services.files import BaseFile, MediaFile, PDFDocumentFile

from .decision_adapter import DecisionAdapter
from .google_common import build_google_client, google_file_content
from .serializers import provider_dump


_MAX_REQUEST_BYTES = 100_000_000
_MAX_PDF_BYTES = 50_000_000
_MEDIA_TYPES = {
    "image": {"png", "jpeg", "webp", "heic", "heif", "gif", "bmp", "tiff"},
    "audio": {"wav", "mp3", "mpeg", "aiff", "aac", "ogg", "flac", "m4a", "opus", "webm", "l16", "alaw", "mulaw"},
    "video": {"mp4", "mpeg", "mov", "avi", "webm", "wmv", "x-flv", "3gpp"},
}
_MIME_ALIASES = {
    "audio/x-wav": "audio/wav", "audio/vnd.wave": "audio/wav", "audio/x-aiff": "audio/aiff",
    "audio/x-m4a": "audio/m4a", "audio/mp4": "audio/m4a", "audio/x-flac": "audio/flac",
    "video/quicktime": "video/mov", "video/x-msvideo": "video/avi", "video/x-ms-wmv": "video/wmv",
}


def _invalid_questions(message: str) -> RequestValidationError:
    return RequestValidationError(message, code="invalid_questions", parameters=("questions",))


def _valid_option_id(key: str) -> bool:
    return (
        1 <= len(key) <= 128 and key == key.strip()
        and all(c == " " or (not c.isspace() and unicodedata.category(c) != "Cc") for c in key)
    )


def _wire_questions(questions: dict[str, DecisionQuestion]) -> dict:
    if not 1 <= len(questions) <= 1000:
        raise _invalid_questions("Google Decisions accepts 1 to 1,000 questions per request.")
    wire = {}
    for name, question in questions.items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise _invalid_questions("Google question IDs must match [A-Za-z0-9_-]{1,64}.")
        entry = {"type": question.type, "instructions": question.instructions}
        if isinstance(question, NoulQuestion):
            criteria = question.model_dump(include={"true_description", "false_description"}, exclude_none=True)
            if criteria:
                entry["criteria"] = criteria
        elif isinstance(question, (ChoiceQuestion, ScoreQuestion)):
            if not 2 <= len(question.criteria) <= 255:
                raise _invalid_questions("Google choice and score questions require 2 to 255 criteria.")
            if isinstance(question, ChoiceQuestion) and not all(map(_valid_option_id, question.criteria)):
                raise _invalid_questions("Invalid Google option ID. Use 1 to 128 characters with only internal ASCII spaces.")
            entry["criteria"] = question.criteria
        else:
            raise _invalid_questions("Google Decisions accepts noul, choice, and score questions.")
        wire[name] = entry
    return wire


def _wire_input(input: DecisionInput, files: list[BaseFile]) -> str | list[dict] | None:
    text = json.dumps(input, ensure_ascii=False, allow_nan=False) if isinstance(input, (dict, list)) else input
    if not files:
        return text
    blocks = [{"type": "text", "text": text}] if text else []
    encoded_bytes = 0
    for file in files:
        if isinstance(file, (MediaFile, PDFDocumentFile)):
            size = len(file.data)
            if isinstance(file, PDFDocumentFile) and size > _MAX_PDF_BYTES:
                raise RequestValidationError("Google inline PDFs are limited to 50 MB.",
                                             code="input_too_large", parameters=("files",))
            encoded_bytes += 4 * ((size + 2) // 3)
            if encoded_bytes > _MAX_REQUEST_BYTES:
                raise RequestValidationError("Google inline requests are limited to 100 MB.",
                                             code="input_too_large", parameters=("files",))
        block = google_file_content(file)
        if block["type"] in _MEDIA_TYPES:
            mime = block["mime_type"].lower()
            mime = _MIME_ALIASES.get(mime, mime)
            if block["type"] == "audio" and mime == "video/webm":
                # The .webm filename mapping defaults to video even for audio-only recordings.
                mime = "audio/webm"
            prefix, _, subtype = mime.partition("/")
            if prefix != block["type"] or subtype not in _MEDIA_TYPES[prefix]:
                raise RequestValidationError("Unsupported media MIME type for Google Decisions.",
                                             code="unsupported_media", parameters=("files",))
            block["mime_type"] = mime
        if block["type"] == "text" and blocks and blocks[-1]["type"] == "text":
            # The API concatenates adjacent text blocks without a delimiter.
            block["text"] = "\n" + block["text"]
        blocks.append(block)
    return blocks


class GoogleDecisionAdapter(DecisionAdapter):
    _build_client = staticmethod(build_google_client)

    @staticmethod
    def _request(model, input, questions, files) -> dict:
        request = {"model": model, "questions": _wire_questions(questions), "input": _wire_input(input, files)}
        if len(json.dumps(request, separators=(",", ":"))) > _MAX_REQUEST_BYTES:
            raise RequestValidationError("Google inline requests are limited to 100 MB.",
                                         code="input_too_large", parameters=("input", "questions", "files"))
        return request

    @staticmethod
    def _result(model, response, questions) -> DecisionResult:
        native = provider_dump(response)
        feedback = native.get("prompt_feedback") or {}
        native_answers = native.get("answers") or {}
        if not native_answers and feedback.get("block_reason"):
            reason = feedback["block_reason"]
            if feedback.get("block_reason_message"):
                reason += ": " + feedback["block_reason_message"]
            answers = {name: RefusalAnswer(reason=reason) for name in questions}
        else:
            answers = {name: parse_answer(answer) for name, answer in native_answers.items()}
        usage = native.get("usage") or {}
        for source, target in (("total_input_tokens", "input_tokens"), ("total_output_tokens", "output_tokens")):
            if source in usage:
                usage[target] = usage.pop(source)
        return DecisionResult(model=model, answers=answers, usage=usage)

    def decide(self, model: str, input: DecisionInput, questions: dict[str, DecisionQuestion],
               files: list[BaseFile]) -> DecisionResult:
        request = self._request(model, input, questions, files)
        response = self.client.decisions.create(**request)
        return self._result(model, response, questions)

    async def decide_async(self, model: str, input: DecisionInput, questions: dict[str, DecisionQuestion],
                           files: list[BaseFile]) -> DecisionResult:
        request = self._request(model, input, questions, files)
        response = await self.client.aio.decisions.create(**request)
        return self._result(model, response, questions)
