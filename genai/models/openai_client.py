"""
Simple AsyncOpenAI wrapper for basic completions with optional logging support.
"""

import logging
from typing import Any, Dict, List, Optional, Union
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

# Set up logger
logger = logging.getLogger(__name__)


def create_openai_client(
    api_key: str,
    model: str = "gpt-4o-mini",
    **kwargs: Any
) -> AsyncOpenAI:
    """
    Create a configured AsyncOpenAI client.

    Args:
        api_key: OpenAI API key
        model: Default model (stored as attribute for convenience)
        **kwargs: Additional AsyncOpenAI parameters

    Returns:
        Configured AsyncOpenAI client with model attribute
    """
    client = AsyncOpenAI(api_key=api_key, **kwargs)
    # Use setattr to avoid type checker issues
    setattr(client, 'model', model)
    return client


async def get_completions(
    client: AsyncOpenAI,
    messages: List[Dict[str, Any]],
    enable_logging: bool = False,
    **kwargs: Any
) -> Any:
    """
    Get completions from OpenAI API.

    Args:
        client: AsyncOpenAI client
        messages: List of message dictionaries with 'role' and 'content' keys
        enable_logging: Whether to log the request/response
        **kwargs: Additional parameters (temperature, max_tokens, etc.)

    Returns:
        OpenAI response object
    """
    # Set default model if not specified
    if 'model' not in kwargs:
        kwargs['model'] = getattr(client, 'model', 'gpt-4o-mini')

    if enable_logging:
        logger.info(f"OpenAI request - Model: {kwargs.get('model')}, Messages: {len(messages)}")

    try:
        response = await client.chat.completions.create(
            messages=messages,  # type: ignore
            **kwargs
        )

        if enable_logging:
            if hasattr(response, 'usage') and response.usage:
                logger.info(f"OpenAI response - Usage: {response.usage}")
            logger.info(f"OpenAI response - Choices: {len(response.choices) if hasattr(response, 'choices') else 0}")

        return response

    except Exception as e:
        if enable_logging:
            logger.error(f"OpenAI request failed: {e}")
        raise


async def get_completion_text(
    client: AsyncOpenAI,
    messages: List[Dict[str, Any]],
    enable_logging: bool = False,
    **kwargs: Any
) -> str:
    """
    Get completion text directly.

    Args:
        client: AsyncOpenAI client
        messages: List of message dictionaries
        enable_logging: Whether to log the request/response
        **kwargs: Additional parameters

    Returns:
        The completion text as a string
    """
    if enable_logging:
        logger.info("Getting completion text from OpenAI")

    response = await get_completions(client, messages, enable_logging=enable_logging, **kwargs)

    if not hasattr(response, 'choices') or not response.choices:
        if enable_logging:
            logger.warning("No choices in OpenAI response")
        return ""

    choice = response.choices[0]

    # Try to access message content (ChatCompletion)
    message = getattr(choice, 'message', None)
    if message is not None:
        content = getattr(message, 'content', None)
        if content:
            if enable_logging:
                logger.info(f"Extracted text content (length: {len(content)})")
            return content

    # Try to access text (legacy Completion)
    text = getattr(choice, 'text', None)
    if text:
        if enable_logging:
            logger.info(f"Extracted legacy text content (length: {len(text)})")
        return text

    if enable_logging:
        logger.warning("No text content found in response")

    return ""


# Example usage:
"""
import asyncio
import logging
from genai.models.openai_client import create_openai_client, get_completion_text, get_completions

# Set up logging to see the OpenAI calls
logging.basicConfig(level=logging.INFO)

async def example():
    client = create_openai_client("your-api-key")

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ]

    # Enable logging for this call
    text = await get_completion_text(client, messages, enable_logging=True)
    print(f"Response: {text}")

    # Get full response with logging
    response = await get_completions(client, messages, temperature=0.5, enable_logging=True)
    print(f"Full response: {response}")

    # Disable logging for other calls (default)
    text2 = await get_completion_text(client, messages)
    print(f"Silent response: {text2}")

    await client.close()
"""
