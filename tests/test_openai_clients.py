from unittest.mock import patch

import pytest

from llm_platform.adapters.openai_adapter import OpenAIAdapter
from llm_platform.adapters.openai_decision_adapter import OpenAIDecisionAdapter


@pytest.mark.parametrize("adapter_class", [OpenAIAdapter, OpenAIDecisionAdapter])
@pytest.mark.parametrize(("organization", "project", "expected"), [
    (None, None, {}),
    ("org-test", None, {"organization": "org-test"}),
    (None, "proj-test", {"project": "proj-test"}),
    ("org-test", "proj-test", {"organization": "org-test", "project": "proj-test"}),
    ("", "  ", {}),
])
def test_openai_client_options(monkeypatch, adapter_class, organization, project, expected):
    adapter = adapter_class()
    for name, value in [("OPENAI_ORGANIZATION_ID", organization), ("OPENAI_PROJECT_ID", project)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    with patch("openai.OpenAI") as sync_client, patch("openai.AsyncOpenAI") as async_client:
        assert adapter.client is sync_client.return_value
        assert adapter.async_client is async_client.return_value
        sync_client.assert_called_once_with(**expected)
        async_client.assert_called_once_with(**expected)
