import os
from unittest.mock import patch

import pytest

from llm import gemini_client


@patch.dict(os.environ, {"GEMINI_API_KEY": "test-gemini-key"}, clear=True)
@patch.object(gemini_client, "OpenAI")
def test_gemini_client_uses_gemini_api_key_and_endpoint(openai_mock):
    gemini_client.get_gemini_client()

    openai_mock.assert_called_once_with(
        api_key="test-gemini-key",
        base_url=gemini_client.GEMINI_BASE_URL,
        timeout=gemini_client.REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
    )


@patch.dict(os.environ, {}, clear=True)
def test_gemini_client_requires_api_key():
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is missing"):
        gemini_client.get_gemini_client()
