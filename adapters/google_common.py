"""Google client and input content shared by Interactions and Decisions."""

import os
from operator import attrgetter

from llm_platform.services.files import (
    AudioFile, BaseFile, ExcelDocumentFile, ImageFile, PDFDocumentFile,
    PowerPointDocumentFile, TextDocumentFile, VideoFile, WordDocumentFile,
)


def build_google_client():
    api_key = os.getenv("GOOGLE_GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_GEMINI_API_KEY environment variable not set.")
    from google import genai

    return genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})


def google_file_content(file: BaseFile, *, mime_type=attrgetter("mime_type"), api="Gemini Decisions API") -> dict:
    if isinstance(file, (TextDocumentFile, ExcelDocumentFile, WordDocumentFile, PowerPointDocumentFile)):
        return {"type": "text", "text": f'<document name="{file.name}">{file.text}</document>'}
    for file_class, kind in (
        (ImageFile, "image"), (AudioFile, "audio"), (VideoFile, "video"), (PDFDocumentFile, "document"),
    ):
        if isinstance(file, file_class):
            return {"type": kind, "data": file.base64, "mime_type": mime_type(file)}
    raise TypeError(f"Unsupported file type for {api}: {type(file).__name__}")
