"""Runs the real page with fake models, so a broken import or widget fails here."""
from pathlib import Path

import numpy as np
import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def page(monkeypatch):
    import answer
    import models

    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.setattr(models, "load_encoder", lambda: lambda texts: np.array([[len(t), 1.0] for t in texts]))
    monkeypatch.setattr(models, "load_reranker", lambda: lambda q, texts: np.arange(len(texts), 0, -1.0))
    monkeypatch.setattr(answer, "ask_model", lambda client, messages: "It is registered [1].")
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
