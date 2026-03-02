"""Tests for dataset formatters."""

from __future__ import annotations

import pytest

from src.data.formatters import (
    AlpacaFormatter,
    ChatMLFormatter,
    ShareGPTFormatter,
    get_formatter,
)


class TestAlpacaFormatter:
    def test_format_with_input(self) -> None:
        formatter = AlpacaFormatter()
        sample = {
            "instruction": "Translate to French",
            "input": "Hello world",
            "output": "Bonjour le monde",
        }
        result = formatter.format(sample)
        assert "### Instruction:" in result
        assert "Translate to French" in result
        assert "### Input:" in result
        assert "Hello world" in result
        assert "### Response:" in result
        assert "Bonjour le monde" in result

    def test_format_without_input(self) -> None:
        formatter = AlpacaFormatter()
        sample = {
            "instruction": "Tell me a joke",
            "output": "Why did the chicken cross the road?",
        }
        result = formatter.format(sample)
        assert "### Instruction:" in result
        assert "### Input:" not in result
        assert "### Response:" in result

    def test_format_empty_input(self) -> None:
        formatter = AlpacaFormatter()
        sample = {
            "instruction": "Tell me a joke",
            "input": "",
            "output": "A joke",
        }
        result = formatter.format(sample)
        assert "### Input:" not in result

    def test_format_batch(self) -> None:
        formatter = AlpacaFormatter()
        samples = [
            {"instruction": "Q1", "output": "A1"},
            {"instruction": "Q2", "output": "A2"},
        ]
        results = formatter.format_batch(samples)
        assert len(results) == 2


class TestShareGPTFormatter:
    def test_format_conversation(self) -> None:
        formatter = ShareGPTFormatter()
        sample = {
            "conversations": [
                {"from": "human", "value": "Hello"},
                {"from": "gpt", "value": "Hi there!"},
            ]
        }
        result = formatter.format(sample)
        assert "<|user|>" in result
        assert "Hello" in result
        assert "<|assistant|>" in result
        assert "Hi there!" in result

    def test_to_messages(self) -> None:
        formatter = ShareGPTFormatter()
        sample = {
            "conversations": [
                {"from": "system", "value": "You are helpful"},
                {"from": "human", "value": "Hi"},
                {"from": "gpt", "value": "Hello"},
            ]
        }
        messages = formatter.to_messages(sample)
        assert len(messages) == 3
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[2]["role"] == "assistant"

    def test_empty_conversations(self) -> None:
        formatter = ShareGPTFormatter()
        result = formatter.format({"conversations": []})
        assert result == ""


class TestChatMLFormatter:
    def test_format_messages(self) -> None:
        formatter = ChatMLFormatter()
        sample = {
            "messages": [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ]
        }
        result = formatter.format(sample)
        assert "<|im_start|>system" in result
        assert "<|im_start|>user" in result
        assert "<|im_start|>assistant" in result
        assert "<|im_end|>" in result

    def test_format_from_fields(self) -> None:
        formatter = ChatMLFormatter()
        sample = {
            "system": "Be brief",
            "user": "Hi",
            "assistant": "Hey",
        }
        result = formatter.format(sample)
        assert "<|im_start|>system" in result
        assert "Be brief" in result

    def test_to_messages_from_fields(self) -> None:
        formatter = ChatMLFormatter()
        sample = {"user": "Hi", "assistant": "Hello"}
        messages = formatter.to_messages(sample)
        assert len(messages) == 2
        assert messages[0]["role"] == "user"


class TestGetFormatter:
    def test_get_alpaca(self) -> None:
        formatter = get_formatter("alpaca")
        assert isinstance(formatter, AlpacaFormatter)

    def test_get_sharegpt(self) -> None:
        formatter = get_formatter("sharegpt")
        assert isinstance(formatter, ShareGPTFormatter)

    def test_get_chatml(self) -> None:
        formatter = get_formatter("chatml")
        assert isinstance(formatter, ChatMLFormatter)

    def test_unknown_format(self) -> None:
        with pytest.raises(ValueError, match="Unknown format"):
            get_formatter("unknown")
