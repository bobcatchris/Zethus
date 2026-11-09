"""Card titles a person can read.

Form:  <topic> - <what is done> for <machine or gpu>      (at most 70 characters, no msg-numbers, no sentences)
  good:  "H3 Flash - port for RX 7900 XTX"      "Launcher - keep old photos in a long chat"
  bad:   "Owner msg-617 (the same ask again: get me an update on the models performance, review whats going wrong here) and ..."

Order of choice for a card:  1. its line in titles.tsv (written by a person)   2. auto_title() of the board row's own words.
`kb lint-titles` lists the cards whose title is still a sentence, a quote or an msg-number.
"""
from __future__ import annotations

import os
import re

MAX = 70
HERE = os.path.dirname(os.path.abspath(__file__))
TSV = os.path.join(HERE, "titles.tsv")


def load_overrides(path: str = TSV) -> dict[str, str]:
    out: dict[str, str] = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.rstrip("\n")
            if line and not line.startswith("#") and "\t" in line:
                k, v = line.split("\t", 1)
                out[k.strip()] = v.strip()
    return out


def _cut(s: str, n: int = MAX) -> str:
    s = s.strip()
    if len(s) <= n:
        return s
    s = s[:n].rsplit(" ", 1)[0].rstrip(" ,;:-(")
    return s + "..."


def auto_title(title: str, text: str = "") -> str:
    """A readable short title from the row's own bold lead. A person's line in titles.tsv beats this."""
    t = re.sub(r"`", "", title).strip()
    t = re.sub(r"^\((?:my addition|built by me|agent on|open,|found)[^)]*\)\s*", "", t, flags=re.I)
    t = re.sub(r"\s+Possible gain:.*$", "", t)
    t = re.sub(r"^msgs?-\d+(?:[/, and]+msg-\d+)*\s+(?=\()", "", t)
    t = re.sub(r"^\(\d{1,2}:\d{2}[^)]*\)(?:\s*,\s*\([^)]*\))*:?\s*", "", t)                       # "(14:18): "quote"" -> the quote
    t = re.sub(r"^(?:Own work under owner|Owner chat message|My own finding \d{1,2}:\d{2})[^:\"(]*[:(]?\s*", "", t, flags=re.I)
    eng = re.match(r"ENGINE[.:]\s*(.*)", t)
    if eng:
        t = "Engine - " + eng.group(1)
    if t.startswith(('"', "“")):
        return _cut("Owner asked: " + t.strip("\"“” .:;,").split("\"")[0])
    # "Owner msg-617 (14:08: "the words") ..." -> the owner's words
    m = re.match(r"Owner msgs?[- ]\d+[^\"(]*\(([^)]*?)\)", t)
    q = re.search(r"[\"“]([^\"”]{12,})[\"”]", t[:260]) if t.lower().startswith("owner msg") else None
    if not q and text and t.lower().startswith("owner msg"):
        q = re.search(r"[\"“]([^\"”]{12,})[\"”]", text)
    if q:
        return _cut("Owner asked: " + q.group(1).strip().rstrip("."))
    if m:
        inner = re.sub(r"^\d{1,2}:\d{2}[^:]*:\s*", "", m.group(1)).strip()
        return _cut("Owner asked: " + inner.rstrip("."))
    t = re.sub(r"^(?:Owner |own work under )?msgs?[- ]\d+(?:[/, and]+msg-\d+)*\s*", "", t, flags=re.I)
    t = re.sub(r"\s*\((?:owner |from |see )?msg-\d+[^)]*\)", "", t)
    t = re.sub(r"\s*\(?\bmsg-\d+(?:/msg-\d+)*\)?", "", t)
    # first clause
    for sep in (" - ", ". ", ": ", " (", "; "):
        head = t.split(sep, 1)[0]
        if len(head) >= 22:
            t = head
            break
    t = t.strip().rstrip(".:;,- ")
    t = re.sub(r"^(?:Try|Show|Find out|Find|Make|Fix|Build|Run|Test|Say|Tell|Get|Keep|Write|Read)\b:?\s*",
               lambda m: m.group(0).strip(" :") + " ", t)
    return _cut(t[:1].upper() + t[1:])


BAD = re.compile(r"msg-\d|^Owner msg|^\(|\b(?:my addition|Read as)\b", re.I)


def lint(title: str) -> list[str]:
    """Why a title is not readable (empty = fine). `title` is the part after `B-123: `."""
    why = []
    if len(title) > MAX + 3:
        why.append(f"longer than {MAX} characters")
    if BAD.search(title):
        why.append("holds an msg-number, or opens with a bracket or with 'Owner msg'")
    if title.count(". ") >= 1:
        why.append("is a sentence")
    return why
