import pytest

from spelling import Speller, distance

SPELLER = Speller(["An internship is free. Get a receipt for your donation.",
                   "Volunteers refused the spend. The founder is here."],
                  {"refund", "form", "salary", "student", "stipend", "found"})


@pytest.mark.parametrize("a, b, slips", [
    ("here", "here", 0), ("hered", "here", 1), ("recipt", "receipt", 1), ("intrenship", "internship", 1),
    ("form", "from", 1), ("cat", "dog", 3)])
def test_distance(a, b, slips):
    assert distance(a, b) == distance(b, a) == slips


@pytest.mark.parametrize("typed, fixed", [
    ("can a student intern hered", "can a student intern here"),
    ("Recipt for my donatoin?", "Receipt for my donation?"),
    ("who is the foundr", "who is the founder"),
    ("how do i get an intrenshp", "how do i get an internship")])
def test_misspelled_words_are_fixed(typed, fixed):
    assert SPELLER.fix(typed) == fixed


@pytest.mark.parametrize("question", [
    "Is there a form?",                # a real word, though 'from' is close
    "Can it be refunded?",             # the list has only 'refund', and 'refused' would change the meaning
    "Is there a stipend?",
    "Write to recipt@example.com",     # an email address
    "What is AAGAN9381E25LK02?",       # a code
    "Who is Zxqwv?"])                  # nothing is close
def test_everything_else_is_left_alone(question):
    assert SPELLER.fix(question) == question
