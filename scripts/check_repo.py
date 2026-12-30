"""Repository health check (run locally and in CI).

1. Every relative Markdown link points to an existing file/folder, and every #anchor to an existing heading.
2. No private/local paths or identifiers leak into the repo.

Usage:  python scripts/check_repo.py
Exit code 1 on any problem.
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
TEXT_EXT = {".md", ".py", ".yml", ".yaml", ".ipynb", ".tsv", ".ics", ".txt", ".gitignore", ".gitattributes"}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", ".ipynb_checkpoints", "__pycache__"}
SKIP_FILES = {"check_repo.py"}
# Patterns that must never be published (local paths, private folder names, corporate identifiers).
FORBIDDEN = [r"[A-Za-z]:\\Users\\", r"OneDrive", r"corpdir", r"mercedes-benz\.com", r"\bknagaja\b",
             r"_Fetched", r"Study-Plan[/\\]", r"\.ps1\b"]
LINK_RE = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\((<[^>]+>|[^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_LINK_RE = re.compile(r"""(?:href|src)=["']([^"']+)["']""")
HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")


def files() -> list[Path]:
    out = []
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS):
            out.append(p)
    return out


def slug(heading: str) -> str:
    """GitHub-style heading anchor."""
    h = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    h = re.sub(r"[`*_]", "", h).strip().lower()
    h = "".join(ch for ch in h if ch in " -" or unicodedata.category(ch)[0] in "LN")
    return h.replace(" ", "-")


def anchors(md: Path) -> set[str]:
    seen: dict[str, int] = {}
    result = set()
    in_fence = False
    for line in md.read_text(encoding="utf-8-sig").splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            s = slug(m.group(1))
            k = seen.get(s, 0)
            result.add(s if k == 0 else f"{s}-{k}")
            seen[s] = k + 1
    return result


def check_links(md: Path, cache: dict[Path, set[str]]) -> list[str]:
    problems = []
    text = md.read_text(encoding="utf-8-sig")
    text = re.sub(r"(?ms)^```.*?^```", "", text)
    targets = [m.group(1) for m in LINK_RE.finditer(text)] + HTML_LINK_RE.findall(text)
    for raw in targets:
        t = raw[1:-1] if raw.startswith("<") else raw
        if re.match(r"^[a-z][a-z0-9+.-]*:", t, re.I):
            continue
        path_part, _, frag = t.partition("#")
        dest = md if not path_part else (md.parent / unquote(path_part)).resolve()
        if not dest.exists():
            problems.append(f"{md.relative_to(ROOT)}: broken link -> {raw}")
            continue
        if frag and dest.is_file() and dest.suffix == ".md":
            if dest not in cache:
                cache[dest] = anchors(dest)
            if unquote(frag).lower() not in cache[dest]:
                problems.append(f"{md.relative_to(ROOT)}: missing anchor -> {raw}")
    return problems


def main() -> int:
    problems: list[str] = []
    cache: dict[Path, set[str]] = {}
    forbidden = re.compile("|".join(FORBIDDEN), re.I)
    for p in files():
        if p.name in SKIP_FILES:
            continue
        if p.suffix in TEXT_EXT or p.name in TEXT_EXT:
            text = p.read_text(encoding="utf-8-sig", errors="replace")
            for i, line in enumerate(text.splitlines(), 1):
                m = forbidden.search(line)
                if m:
                    problems.append(f"{p.relative_to(ROOT)}:{i}: forbidden text '{m.group(0)}'")
        if p.suffix == ".md":
            problems += check_links(p, cache)
    for line in problems:
        print(line)
    print(f"check_repo: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
