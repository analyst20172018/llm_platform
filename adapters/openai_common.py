"""Client settings shared by OpenAI chat and decision adapters."""

import os


def openai_client_options() -> dict[str, str]:
    options = {}
    if organization := os.getenv("OPENAI_ORGANIZATION_ID", "").strip():
        options["organization"] = organization
    if project := os.getenv("OPENAI_PROJECT_ID", "").strip():
        options["project"] = project
    return options
