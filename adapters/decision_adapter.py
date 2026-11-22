"""Adapter contract for stateless, named decision questions."""

import asyncio
from abc import ABC, abstractmethod
from functools import cached_property

from dotenv import load_dotenv

from llm_platform.decisions import DecisionInput, DecisionQuestion, DecisionResult
from llm_platform.services.files import BaseFile


load_dotenv()


class DecisionAdapter(ABC):
    @cached_property
    def client(self):
        return self._build_client()

    @abstractmethod
    def _build_client(self):
        """Create this provider's SDK client on first use."""

    @abstractmethod
    def decide(self, model: str, input: DecisionInput, questions: dict[str, DecisionQuestion],
               files: list[BaseFile]) -> DecisionResult:
        """Evaluate the named questions together against the explicit input."""

    async def decide_async(self, model: str, input: DecisionInput, questions: dict[str, DecisionQuestion],
                           files: list[BaseFile]) -> DecisionResult:
        return await asyncio.to_thread(self.decide, model, input, questions, files)
