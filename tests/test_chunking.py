# Author: Komlan Wussinu
# Course: COMP 4451 - Large Language Models
# Project: NIST Zero Trust RAG Assistant
# Date: November 16, 2026

from src.chunking import count_tokens, clean_text


def test_token_count():
    assert count_tokens("Zero Trust Architecture") > 0


def test_clean_text():
    text = "NIST SP 800-207\nZero Trust Architecture"
    cleaned = clean_text(text)

    assert "NIST SP 800-207" not in cleaned
    assert "Zero Trust Architecture" in cleaned
