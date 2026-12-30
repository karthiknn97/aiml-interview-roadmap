"""Convert the flashcard decks and interview gems into Anki-importable TSV files.

Usage:
    python scripts/make_anki.py              # both flashcards/ and interview-gems/
    python scripts/make_anki.py flashcards   # only one of them

Anki: File > Import > choose a .tsv > Type "Basic", Field separator "Tab", "Allow HTML" on.
Columns: Front, Back, Tags.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = "#separator:tab\n#html:true\n#tags column:3"


def _escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _inline(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", s)


def _write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(HEADER + "\n" + "\n".join(lines) + "\n")


def _decks(folder: Path) -> list[Path]:
    return sorted((p for p in folder.glob("*.md") if re.match(r"^\d\d-", p.name)), key=lambda p: p.name)


# ---------------------------------------------------------------- flashcards
CARD_RE = re.compile(r"(?ms)^\*\*Q:\*\*\s*(.+?)\r?\n\*\*A:\*\*\s*(.+?)(?=\r?\n\s*\r?\n|\r?\n\*\*Q:\*\*|\Z)")


def card_html(s: str) -> str:
    s = _inline(_escape(s.strip()))
    return re.sub(r"\r?\n", "<br>", s.replace("\t", " "))


def build_flashcards(folder: Path) -> int:
    out = folder / "anki"
    everything: list[str] = []
    for f in _decks(folder):
        tag = "aiml::" + re.sub(r"^\d\d-", "", f.stem)
        text = f.read_text(encoding="utf-8-sig")
        cards = CARD_RE.findall(text)
        lines = [f"{card_html(q)}\t{card_html(a)}\t{tag}" for q, a in cards]
        _write(out / f"{f.stem}.tsv", lines)
        everything += lines
        declared = len(re.findall(r"(?m)^\*\*Q:\*\*", text))
        warn = f"  (WARNING: {declared} questions found)" if declared != len(cards) else ""
        print(f"{f.name:<32} {len(cards):>3} cards{warn}")
    _write(out / "all-decks.tsv", everything)
    print(f"Total: {len(everything)} cards -> {out}")
    return len(everything)


# ---------------------------------------------------------------- interview gems
FENCE_RE = re.compile(r"(?ms)^\s*```[^\r\n]*\r?\n(.*?)^\s*```\s*$")
GEM_RE = re.compile(r"(?ms)^### ([A-Z]+-\d+)\.\s*(.+?)\r?\n(.*?)(?=^#{2,3} |^---\s*$|\Z)")
TITLE_RE = re.compile(r"^(.*?)\s+`([★☆]{3})`\s+`([^`]+)`\s*$")
RAPID_SECTION_RE = re.compile(r"(?ms)^## Rapid-fire.*?\r?\n(.*?)(?=^## |\Z)")
RAPID_LINE_RE = re.compile(r"(?m)^- (.+?)\s*(?:→|->)\s*(.+?)\s*$")


def gem_html(s: str) -> str:
    """Odd-indexed split parts are fenced code blocks: keep them verbatim inside <pre>."""
    parts = FENCE_RE.split(s.strip())
    out = []
    for i, part in enumerate(parts):
        p = _escape(part)
        if i % 2:
            out.append("<pre>" + re.sub(r"\r?\n", "<br>", p.rstrip().replace("\t", "    ")) + "</pre>")
            continue
        p = _inline(p)
        p = re.sub(r"(?m)^(\s*)[-*] ", "\\1• ", p)
        p = re.sub(r"(https?://[^\s,<]+)", r'<a href="\1">\1</a>', p)
        out.append(re.sub(r"\r?\n", "<br>", p.strip().replace("\t", " ")))
    return "<br>".join(x for x in out if x)


def gem_field(body: str, name: str, nxt: str) -> str:
    m = re.search(r"(?s)\*\*" + re.escape(name) + r"\*\*\s*(.*?)(?=\r?\n\*\*(" + re.escape(nxt) + r")\*\*|\Z)", body)
    return m.group(1).strip() if m else ""


def build_gems(folder: Path) -> int:
    out = folder / "anki"
    everything: list[str] = []
    total = total_rapid = 0
    for f in _decks(folder):
        topic = "gems::" + re.sub(r"^\d\d-", "", f.stem)
        text = f.read_text(encoding="utf-8-sig")
        lines: list[str] = []
        gems = list(GEM_RE.finditer(text))
        for g in gems:
            title, level, typ = g.group(2).strip(), "", ""
            tm = TITLE_RE.match(title)
            if tm:
                title, level, typ = tm.groups()
            body = g.group(3)
            why = gem_field(body, "Why it's asked:", "Strong answer:")
            answer = gem_field(body, "Strong answer:", "Follow-ups:")
            follow = gem_field(body, "Follow-ups:", "Trap:")
            trap = gem_field(body, "Trap:", "Source:")
            src = gem_field(body, "Source:", "NONE")
            front = f"<b>{g.group(1)}</b> " + gem_html(title)
            if level:
                front += f"<br><small>{level} · {typ}</small>"
            back = (f"<i>Why asked:</i> {gem_html(why)}<br><br><b>Answer</b><br>{gem_html(answer)}"
                    f"<br><br><b>Follow-ups</b><br>{gem_html(follow)}<br><br><b>Trap:</b> {gem_html(trap)}"
                    f"<br><br><small>{gem_html(src)}</small>")
            tags = [topic]
            stars = level.count("★")
            if stars:
                tags.append(f"gems::level-{stars}")
            tags += [f"gems::{t}" for t in re.split(r"[|,/ ]+", typ) if t]
            lines.append(f"{front}\t{back}\t{' '.join(tags)}")
        rapid = 0
        rm = RAPID_SECTION_RE.search(text)
        if rm:
            for q, a in RAPID_LINE_RE.findall(rm.group(1)):
                lines.append(f"{gem_html(q)}\t{gem_html(a)}\t{topic} gems::rapid-fire")
                rapid += 1
        _write(out / f"{f.stem}.tsv", lines)
        everything += lines
        declared = len(re.findall(r"(?m)^### [A-Z]+-\d+\.", text))
        warn = f"  (WARNING: {declared} headings found)" if declared != len(gems) else ""
        print(f"{f.name:<36} {len(gems):>3} gems + {rapid:>2} rapid-fire{warn}")
        total += len(gems)
        total_rapid += rapid
    _write(out / "all-gems.tsv", everything)
    print(f"Total: {total} gems + {total_rapid} rapid-fire = {len(everything)} cards -> {out}")
    return len(everything)


def main(argv: list[str]) -> None:
    targets = argv or ["flashcards", "interview-gems"]
    for t in targets:
        folder = Path(t) if Path(t).is_absolute() else ROOT / t
        if folder.name == "interview-gems":
            build_gems(folder)
        else:
            build_flashcards(folder)


if __name__ == "__main__":
    main(sys.argv[1:])
