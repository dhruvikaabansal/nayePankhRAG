"""
Refresh the knowledge base from NayePankh's public website:

    python website.py

The pages are saved to data/nayepankh.json, so the chatbot starts quickly, still
works if the site is down, and is always measured against the same text.
"""
import datetime
import json
import re
import time
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

SITE = "https://nayepankh.com/"
SAVED = Path(__file__).parent / "data" / "nayepankh.json"
PAGES = """about programs volunteer internship internship-roles fundraising-internship colleges contact certificates
verify-ngo impact-numbers terms privacy donate donate-food donate-education donate-women-health 80g-guide 80g-receipt
80g-calculator 80g-old-vs-new-regime pan-for-80g-receipt""".split()
# Bank details could go out of date here, and nobody should pay on a demo's word.
# The stories are quotes from named interns.
LEAVE_OUT = ("Or give directly", "I just paid", "Stories", "Your next step", "Your details", "Before you go",
             "Calculator", "Please don't go")
BUTTONS = re.compile(r"(?:(?:Donate|Apply|View|Join|Become|Verify one)\b[^.?!]{0,40})+")

HEADINGS = {"h1", "h2", "h3"}
IGNORED = {"script", "style", "svg", "nav", "footer", "form", "head", "noscript"}
BLOCKS = {"p", "li", "tr", "div", "br", "dt"}


class Sections(HTMLParser):
    """Splits a page into (heading, text). A button that asks a question is a heading too."""

    def __init__(self):
        super().__init__()
        self.sections, self.ignoring, self.heading = [["", ""]], 0, None

    def handle_starttag(self, tag, attrs):
        if tag in IGNORED:
            self.ignoring += 1
        elif tag in HEADINGS or tag == "button":
            self.heading = ""
        elif tag in BLOCKS:
            self.handle_data("\n")
        elif tag in ("b", "span"):
            self.handle_data(" ")
        elif tag in ("td", "th", "dd"):
            self.handle_data(" | ")

    def handle_endtag(self, tag):
        if tag in IGNORED:
            self.ignoring = max(0, self.ignoring - 1)
        elif (tag in HEADINGS or tag == "button") and self.heading is not None:
            heading, self.heading = " ".join(self.heading.split()).replace(" .", "."), None
            if tag in HEADINGS or heading.endswith("?"):
                self.sections.append([re.sub(r"^\d+\. ", "", heading), ""])
        elif tag == "b":
            self.handle_data(": ")
        elif tag in ("span", "option"):
            self.handle_data(" ")
        elif tag in BLOCKS - {"dt"}:  # a term stays on the line of its value
            self.handle_data("\n")

    def handle_data(self, data):
        if self.ignoring:
            return
        if self.heading is not None:
            self.heading += data
        else:
            self.sections[-1][1] += data


def lines(text):
    tidy = (" ".join(line.split()).strip("|✓ ").replace(" :", ":").replace("::", ":").replace(".:", ".")
            for line in text.split("\n"))
    return [line for line in tidy if len(re.findall(r"[A-Za-z]{2,}", line)) > 1 and not BUTTONS.fullmatch(line)]


def read_page(html):
    parser = Sections()
    parser.feed(html)
    return [(heading, lines(text)) for heading, text in parser.sections if not heading.startswith(LEAVE_OUT)]


def build(pages):
    """pages: {name: html}. A line found on more than three pages is a banner, so it is dropped."""
    read = {name: read_page(html) for name, html in pages.items()}
    seen = Counter(line for sections in read.values() for line in {x for _, found in sections for x in found})
    passages = []
    for name, sections in read.items():
        page = name.replace("-", " ").capitalize()
        for heading, found in sections:
            text = "\n".join(line for line in found if seen[line] <= 3)
            if len(text) >= 40:
                passages.append({"title": f"{page}: {heading}" if heading else page, "text": text,
                                 "source": SITE + name})
    return passages


def main():
    pages = {}
    for name in PAGES:
        request = urllib.request.Request(SITE + name, headers={"User-Agent": "nayepankh-rag-student-demo"})
        with urllib.request.urlopen(request, timeout=30) as reply:
            pages[name] = reply.read().decode("utf-8")
        time.sleep(0.5)
    passages = build(pages)
    if len(passages) < 50:
        raise SystemExit(f"Only {len(passages)} passages found. The site's layout may have changed. Nothing was saved.")
    SAVED.write_text(json.dumps({"fetched": datetime.date.today().isoformat(), "passages": passages},
                                indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(passages)} passages from {len(pages)} pages.")


if __name__ == "__main__":
    main()
