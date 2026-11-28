"""
Token counter for LLM queries and responses.

This module provides functions to count tokens for different LLM providers.
"""

from typing import Optional
import tiktoken


def count_openai_tokens(text: str, model: str = "gpt-4") -> int:
    """
    Count tokens for OpenAI models using tiktoken.

    Args:
        text: The text to count tokens for
        model: The OpenAI model name (default: "gpt-4")

    Returns:
        Number of tokens

    Example:
        >>> query = "What is the capital of France?"
        >>> tokens = count_openai_tokens(query, model="gpt-4")
        >>> print(f"Tokens: {tokens}")
        Tokens: 7
    """
    try:
        # Try to get encoding for specific model
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        # Fallback to cl100k_base for newer models (gpt-4, gpt-5.2, etc.)
        encoding = tiktoken.get_encoding("cl100k_base")

    return len(encoding.encode(text))


def count_llama_tokens(text: str) -> int:
    """
    Approximate token count for Llama models.

    Uses a simple heuristic: ~4 characters per token (common approximation).

    Args:
        text: The text to count tokens for

    Returns:
        Approximate number of tokens

    Example:
        >>> query = "What is machine learning?"
        >>> tokens = count_llama_tokens(query)
        >>> print(f"Approximate tokens: {tokens}")
        Approximate tokens: 6
    """
    # Simple approximation: 1 token ≈ 4 characters
    # This is a rough estimate and may vary
    return max(1, len(text) // 4)


def count_tokens(text: str, provider: str = "openai", model: Optional[str] = None) -> int:
    """
    Count tokens based on provider.

    Args:
        text: The text to count tokens for
        provider: LLM provider name ("openai", "meta-llama", etc.)
        model: Optional model name for provider-specific counting

    Returns:
        Number of tokens

    Example:
        >>> query = "Explain quantum computing"
        >>> openai_tokens = count_tokens(query, provider="openai", model="gpt-4")
        >>> llama_tokens = count_tokens(query, provider="meta-llama")
        >>> print(f"OpenAI: {openai_tokens}, Llama: {llama_tokens}")
        OpenAI: 4, Llama: 6
    """
    provider = provider.lower()

    if provider == "openai":
        model = model or "gpt-4"
        return count_openai_tokens(text, model)

    elif provider in ("meta-llama", "llama"):
        return count_llama_tokens(text)

    else:
        # Default fallback: use character-based approximation
        return max(1, len(text) // 4)


def count_tokens_from_messages(messages: list, provider: str = "openai", model: Optional[str] = None) -> int:
    """
    Count tokens from a list of chat messages.

    Args:
        messages: List of message dicts with 'role' and 'content' keys
        provider: LLM provider name
        model: Optional model name

    Returns:
        Total number of tokens across all messages

    Example:
        >>> messages = [
        ...     {"role": "user", "content": "Hello!"},
        ...     {"role": "assistant", "content": "Hi there! How can I help?"}
        ... ]
        >>> total_tokens = count_tokens_from_messages(messages)
        >>> print(f"Total tokens: {total_tokens}")
        Total tokens: 15
    """
    total_tokens = 0

    for message in messages:
        # Count tokens for message content
        content = message.get("content", "")
        if content:
            total_tokens += count_tokens(content, provider, model)

        # Add overhead for message formatting (role, etc.)
        # OpenAI typically adds ~4 tokens per message for formatting
        if provider == "openai":
            total_tokens += 4

    # Add 3 tokens for assistant reply priming
    if provider == "openai":
        total_tokens += 3

    return total_tokens


def estimate_tokens_from_length(text: str) -> int:
    """
    Quick token estimation without external libraries.

    Uses simple heuristic: ~4 characters per token.

    Args:
        text: The text to estimate tokens for

    Returns:
        Estimated number of tokens

    Example:
        >>> text = "This is a sample sentence for token estimation."
        >>> tokens = estimate_tokens_from_length(text)
        >>> print(f"Estimated tokens: {tokens}")
        Estimated tokens: 12
    """
    return max(1, len(text) // 4)
