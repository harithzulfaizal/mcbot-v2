"""
Simple tests for OpenAI wrapper functions.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from genai.models import create_openai_client, get_completion_text, get_completions


@pytest.fixture
def mock_api_key():
    """Mock API key for testing."""
    return "test-api-key-12345"


@pytest.fixture
def sample_messages():
    """Sample messages for testing."""
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello, how are you?"}
    ]


@pytest.fixture
def mock_chat_completion():
    """Mock ChatCompletion response."""
    mock_message = MagicMock()
    mock_message.content = "Hello! I'm doing well, thank you for asking."

    mock_choice = MagicMock()
    mock_choice.message = mock_message

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    return mock_response


def test_create_openai_client(mock_api_key):
    """Test client creation."""
    with patch('genai.models.openai_client.AsyncOpenAI') as mock_openai:
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        client = create_openai_client(mock_api_key, model="gpt-4-turbo")

        mock_openai.assert_called_once_with(api_key=mock_api_key)
        assert getattr(client, 'model', None) == "gpt-4-turbo"


@pytest.mark.asyncio
async def test_get_completion_text_success(mock_api_key, sample_messages, mock_chat_completion):
    """Test successful get_completion_text call."""
    with patch('genai.models.openai_client.AsyncOpenAI') as mock_openai:
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_chat_completion)
        mock_openai.return_value = mock_client

        client = create_openai_client(mock_api_key)
        text = await get_completion_text(client, sample_messages)

        assert text == "Hello! I'm doing well, thank you for asking."


@pytest.mark.asyncio
async def test_get_completion_text_empty_response(mock_api_key, sample_messages):
    """Test get_completion_text with empty response."""
    mock_response = MagicMock()
    mock_response.choices = []

    with patch('genai.models.openai_client.AsyncOpenAI') as mock_openai:
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_openai.return_value = mock_client

        client = create_openai_client(mock_api_key)
        text = await get_completion_text(client, sample_messages)

        assert text == ""


@pytest.mark.asyncio
async def test_get_completions_success(mock_api_key, sample_messages, mock_chat_completion):
    """Test successful get_completions call."""
    with patch('genai.models.openai_client.AsyncOpenAI') as mock_openai:
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_chat_completion)
        mock_openai.return_value = mock_client

        client = create_openai_client(mock_api_key)
        response = await get_completions(client, sample_messages, temperature=0.5)

        assert response == mock_chat_completion
        mock_client.chat.completions.create.assert_called_once()


if __name__ == "__main__":
    # Run basic tests
    pytest.main([__file__, "-v"])
