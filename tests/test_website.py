from website import build, lines, read_page

PAGE = """<html><head><title>x</title></head><body><nav><p>Home and menu links</p></nav><main>
<h1>Our <span>receipts</span>.</h1><p>We email a receipt after you donate.</p><p>Donate Now</p>
<table><tr><th>PAN</th><td>Ten characters, without spaces.</td></tr></table>
<dl><dt>Registration Number</dt><dd>UP/2022/0304922</dd></dl>
<h2>Common questions</h2><button>1. Can I pay by UPI?</button><p>Yes, UPI and cards are accepted.</p>
<h2>Or give directly, no form needed</h2><p>Account number 1234 5678 90</p>
<script>var hidden = "not for reading";</script></main></body></html>"""


def test_headings_and_questions_start_sections():
    assert [heading for heading, _ in read_page(PAGE)] == ["", "Our receipts.", "Common questions", "Can I pay by UPI?"]


def test_tables_and_lists_keep_each_value_beside_its_label():
    text = dict(read_page(PAGE))["Our receipts."]
    assert text == ["We email a receipt after you donate.", "PAN | Ten characters, without spaces.",
                    "Registration Number | UP/2022/0304922"]


def test_bank_details_menus_and_scripts_are_left_out():
    text = str(read_page(PAGE))
    assert "1234 5678" not in text and "menu" not in text and "hidden" not in text


def test_a_banner_repeated_on_every_page_is_dropped():
    page = "<h1>Title {}</h1><p>Call us any time.</p><p>This is the only page that says {}, and it matters.</p>"
    passages = build({f"page-{n}": page.format(n, n) for n in range(5)})
    assert len(passages) == 5 and not any("Call us" in p["text"] for p in passages)
    assert passages[0]["source"] == "https://nayepankh.com/page-0"


def test_button_labels_are_not_text():
    assert lines("Donate Now\nView certificates Donate Now\nDonate once, and we email a receipt.") == [
        "Donate once, and we email a receipt."]
