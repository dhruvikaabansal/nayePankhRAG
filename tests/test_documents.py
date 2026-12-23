import io

from pypdf import PdfWriter

from documents import MAX_CHARS, load_upload, load_website, split_long


def test_saved_website_loads():
    passages, read_on = load_website()
    assert len(passages) > 100 and len(read_on) == 10
    assert all(p["source"].startswith("https://nayepankh.com/") and p["text"] and p["title"] for p in passages)


def test_every_piece_fits_and_nothing_is_lost():
    text = " ".join(f"Sentence number {n} says something." for n in range(200))
    pieces = split_long(text)
    assert all(len(p) <= MAX_CHARS for p in pieces)
    assert all(any(f"number {n} says" in p for p in pieces) for n in range(200))


def test_neighbouring_pieces_share_a_sentence():
    pieces = split_long(" ".join(f"Sentence number {n} says something." for n in range(60)))
    assert pieces[0].split(". ")[-1].rstrip(".") in pieces[1]


def test_text_without_sentence_ends_is_still_cut():
    pieces = split_long("x" * 2000)
    assert all(len(p) <= MAX_CHARS for p in pieces)
    assert sum(map(len, pieces)) == 2000


def test_text_upload():
    file = io.BytesIO(b"The library opens\nat nine every day.\n\nBooks are due in two weeks.")
    passages = load_upload("rules.txt", file)
    assert [p["text"] for p in passages] == ["The library opens at nine every day.", "Books are due in two weeks."]
    assert passages[0]["source"] == "rules.txt"


def test_pdf_with_no_text_gives_no_passages():
    writer, file = PdfWriter(), io.BytesIO()
    writer.add_blank_page(200, 200)
    writer.write(file)
    file.seek(0)
    assert load_upload("scan.pdf", file) == []
