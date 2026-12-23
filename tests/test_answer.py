from types import SimpleNamespace

import pytest

from answer import REFUSAL, answer, check, cited, standalone_question

PASSAGES = [
    {"title": "Winter drive 2023", "text": "It reached about 4,000 people in Okhla."},
    {"title": "Tax", "text": "80G gives a 50% deduction."},
]


class FakeModel:
    """Replies with the given lines in turn, and remembers what it was asked."""

    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, messages, **_):
        self.asked.append(list(messages))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.replies.pop(0)))])


@pytest.mark.parametrize("text, expected", [
    ("Yes [1].", [1]), ("Yes [2][1], and [2].", [1, 2]), ("Yes [1, 2].", [1, 2]), ("Yes 【2】.", [2]), ("Yes.", [])])
def test_cited(text, expected):
    assert cited(text) == expected


@pytest.mark.parametrize("reply", [
    "It reached 4,000 people [1].", "It reached 4000 people in 2023 [1].", "You get 50% back [2]."])
def test_supported_answers_pass(reply):
    assert check(reply, PASSAGES) is None


@pytest.mark.parametrize("reply, problem", [
    ("It reached 4,000 people.", "cites no passage"),
    ("It reached 4,000 people [7].", "passage 7, which does not exist"),
    ("It reached 9,000 people [1].", "9000 is not in"),
    ("You get 50% back [1].", "50 is not in")])  # true, but passage 1 does not say it
def test_unsupported_answers_are_caught(reply, problem):
    assert problem in check(reply, PASSAGES)


def test_a_number_from_the_question_is_allowed():
    assert check("Yes, a 700 rupee gift counts [2].", PASSAGES, "Does a gift of 700 count?") is None


def test_a_number_inside_a_name_is_not_a_claim():
    passages = [{"title": "Story", "text": "It began during Covid 2020."}]
    for hyphen in "-\u2010\u2011":
        assert check(f"It began during Covid{hyphen}19 [1].", passages) is None
    assert "2019" in check("It began during Covid in 2019 [1].", passages)


def test_a_worked_out_number_is_withheld_even_if_right():
    passages = [{"title": "Registration", "text": "Renewed in 2026 for 5 years."}]
    assert "2031" in check("It is valid until 2031 [1].", passages)


def test_good_answer_is_returned_with_its_sources():
    result = answer(FakeModel("It reached 4,000 people [1]."), "How many?", PASSAGES)
    assert result["cited"] == [1] and not result["refused"]


def test_a_bad_answer_gets_one_retry_that_names_the_problem():
    model = FakeModel("It reached 9,000 people [1].", "It reached 4,000 people [1].")
    assert "4,000" in answer(model, "How many?", PASSAGES)["text"]
    assert "9000 is not in" in model.asked[1][-1]["content"]


def test_two_bad_answers_are_withheld():
    result = answer(FakeModel("9,000 [1].", "8,000 [1]."), "How many?", PASSAGES)
    assert result["refused"] and result["text"] == REFUSAL and "8000" in result["problem"]


@pytest.mark.parametrize("reply", [REFUSAL, REFUSAL.replace("'", "\u2019"), ""])
def test_refusals_carry_no_sources(reply):
    result = answer(FakeModel(reply), "Who is the CEO?", PASSAGES)
    assert result["refused"] and result["cited"] == []


def test_no_passages_means_no_model_call():
    model = FakeModel()
    assert answer(model, "Anything?", [])["refused"] and model.asked == []


def test_a_first_question_is_not_rewritten():
    model = FakeModel()
    assert standalone_question(model, "Is it tax-deductible?", []) == "Is it tax-deductible?"
    assert model.asked == []


def test_a_follow_up_is_rewritten_using_the_conversation():
    model = FakeModel("How do I get the 80G benefit?")
    history = [{"role": "user", "content": "Is it tax-deductible?"}]
    assert standalone_question(model, "How do I get that?", history) == "How do I get the 80G benefit?"
    assert history[0] in model.asked[0]


@pytest.mark.parametrize("whole", [True, False])
def test_the_model_is_told_when_it_has_the_complete_text(whole):
    model = FakeModel("It reached 4,000 people [1].")
    answer(model, "How many?", PASSAGES, whole=whole)
    assert ("complete text" in model.asked[0][0]["content"]) == whole
