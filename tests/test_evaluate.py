from types import SimpleNamespace

import groq
import httpx
import pytest

import evaluate


@pytest.mark.parametrize("reply, answers, right", [
    ("They get **notebooks**, pencils and bags [1].", ("notebook",), True),
    ("About 1,50,000 people [2][4].", ("150,000",), True),
    ("It was the Central Business District.", ("Central business districts",), True),
    ("It is now open.", ("no",), False)])
def test_contains(reply, answers, right):
    assert evaluate.contains(reply, answers) is right


def test_every_website_question_has_a_passage_that_answers_it():
    passages, asked, no_answer = evaluate.website_questions()
    assert (len(asked), len(no_answer)) == (40, 15)
    assert [q["question"] for q in asked if not any(q["right"](p) for p in passages)] == []


def test_a_run_stopped_by_the_limit_continues_where_it_was(monkeypatch, tmp_path, capsys):
    asked = [{"question": f"q{n}", "right": bool, "answers": ("yes",), "earlier": None} for n in range(3)]
    calls = []

    def answer(client, question, found):
        calls.append(question)
        if len(calls) == 2:
            reply = httpx.Response(429, request=httpx.Request("POST", "https://example.com"))
            raise groq.RateLimitError("limit", response=reply, body=None)
        return {"text": "Yes [1].", "cited": [1], "refused": False, "problem": None}

    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.setattr(evaluate, "CACHE", tmp_path)
    monkeypatch.setattr(evaluate, "answer", answer)
    searcher = SimpleNamespace(search=lambda question: ["passage"])
    evaluate.grade_answers(searcher, asked, [], 0, "log.json")
    assert "1 answers are saved" in capsys.readouterr().out
    evaluate.grade_answers(searcher, asked, [], 0, "log.json")
    assert calls == ["q0", "q1", "q1", "q2"]
    assert "contains the expected answer   3" in capsys.readouterr().out
