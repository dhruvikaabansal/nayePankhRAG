"""Runs the real page with fake models, so a broken import or widget fails here."""
from pathlib import Path

import groq
import httpx
import numpy as np
import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def asked():
    return []


@pytest.fixture
def page(monkeypatch, asked):
    import streamlit

    import answer
    import models

    def ask(client, messages, model=None):
        asked.append(model)
        if model is None and "limit" in messages[-1]["content"]:
            reply = httpx.Response(429, request=httpx.Request("POST", "https://example.com"))
            raise groq.RateLimitError("limit", response=reply, body=None)
        return "It is registered [1]."

    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.setattr(models, "load_encoder", lambda: lambda texts: np.array([[len(t), 1.0] for t in texts]))
    monkeypatch.setattr(models, "load_reranker", lambda: lambda q, texts: np.arange(len(texts), 0, -1.0))
    monkeypatch.setattr(models, "load_english", lambda: {"donation"})
    monkeypatch.setattr(answer, "ask_model", ask)
    streamlit.cache_data.clear()
    streamlit.cache_resource.clear()
    return streamlit_testing.AppTest.from_file(APP, default_timeout=60).run()


def test_page_opens_with_example_questions(page):
    assert not page.exception
    assert len(page.button) == 5  # four examples and "Clear chat"


def test_asking_shows_the_answer_and_how_it_was_found(page):
    page.chat_input[0].set_value("Is my donation tax-deductible?").run()
    assert not page.exception
    assert [m.name for m in page.chat_message] == ["user", "assistant"]
    assert page.dataframe[0].value["Cited"].tolist()[0]
    page.chat_input[0].set_value("And how do I get that?").run()
    assert not page.exception and len(page.chat_message) == 4


def test_the_other_model_answers_when_the_first_is_at_its_limit(page, asked):
    page.chat_input[0].set_value("What is the limit?").run()
    assert not page.error and len(page.chat_message) == 2
    assert asked == [None, "openai/gpt-oss-120b"]


def test_a_repeated_opening_question_is_not_paid_for_twice(page, asked):
    page.chat_input[0].set_value("Is it registered?").run()
    next(b for b in page.button if b.label == "Clear chat").click().run()
    page.chat_input[0].set_value("Is it registered?").run()
    assert len(page.chat_message) == 2 and asked == [None]


def test_a_misspelled_question_is_fixed_and_the_page_says_so(page):
    page.chat_input[0].set_value("Is my donatoin taxable?").run()
    assert not page.exception
    assert any("donation" in c.value for c in page.caption if c.value.startswith("Searched for"))
