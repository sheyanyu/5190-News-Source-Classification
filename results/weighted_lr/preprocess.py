"""Project B: one headline per row, in input order."""
import csv
import re
from urllib.parse import unquote, urlsplit


def _headline(link):
    path = urlsplit(link.strip()).path.rstrip("/")
    slug = unquote(path.rsplit("/", 1)[-1])
    slug = re.sub(r"\.(html?|shtml|php)$", "", slug, flags=re.I)
    words = re.split(r"[-_\s]+", slug.lower())
    return " ".join(w for w in words if w and not re.search(r"\d", w))


def prepare_data(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if rows and rows[0] and rows[0][0].strip().lower() == "url":
        rows = rows[1:]
    texts = [_headline(row[0] if row else "") for row in rows]
    # The evaluator keeps the labels and supplies only masked headlines.
    return texts, [""] * len(texts)
