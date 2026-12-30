"""Generate calendar/study-plan.ics (Outlook / Google / Apple Calendar) from the D1-D28 rows in the 4-week roadmap.

Usage:
    python scripts/make_calendar.py --start 2027-01-04
    python scripts/make_calendar.py --start 2027-02-01 --weekday-start 06:30 --weekend-start 09:00

The start date should be a Monday (D1 = Mon). Times are "floating" local times (no timezone), so they show at
the same clock time wherever you import them. Weekdays = 60 min, weekends = 150 min, as in the roadmap.
"""
from __future__ import annotations

import argparse
import math
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
DAY_ROW_RE = re.compile(r"^\|\s*\*\*D(\d+)\s+\w+\*\*\s*\|")
VISUAL_ROW_RE = re.compile(r"^\|\s*\*\*D\d+\*\*\s*\|")
LOOP = ("Loop: DSA first (timeboxed) -> visual primer + sketch from memory (guides/visual-guides.md) -> "
        "cheatsheet formulas -> must-do gems out loud (interview-gems/) -> log gaps in your gap log "
        "(templates/gap-log.md)")


def strip_md(s: str) -> str:
    s = LINK_RE.sub(r"\1", s)
    return re.sub(r"\*\*|`", "", s).strip()


def cells(row: str) -> list[str]:
    return [c.strip() for c in re.split(r"\s\|\s", row.strip().strip("|"))]


def ics_text(s: str) -> str:
    """Escape per RFC 5545 and fold lines at 75 octets (continuation lines start with a space)."""
    s = s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")
    s = re.sub(r"\r?\n", r"\\n", s)
    out, cur, used, limit = [], "", 0, 74
    for ch in s:
        b = len(ch.encode("utf-8"))
        if used + b > limit:
            out.append(cur)
            cur, used, limit = "", 0, 73
        cur += ch
        used += b
    out.append(cur)
    return "\r\n ".join(out)


def visual_primers(path: Path) -> dict[int, str]:
    found: dict[int, str] = {}
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not VISUAL_ROW_RE.match(line):
            continue
        c = cells(line)
        text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 <\2>", c[1]).replace("**", "")
        text = re.sub("[\U00010000-\U0010FFFF\uFE0F\u23F1]", "", text)
        found[int(re.search(r"D(\d+)", c[0]).group(1))] = re.sub(r"\s{2,}", " ", text).strip()
    return found


def build(start: date, weekday_start: str, weekend_start: str, weekday_min: int, weekend_min: int,
          roadmap: Path, visuals: Path, out_file: Path) -> int:
    if start.weekday() != 0:
        print(f"WARNING: {start} is a {start:%A}; D1 is meant to be a Monday.")
    rows = [l for l in roadmap.read_text(encoding="utf-8-sig").splitlines() if DAY_ROW_RE.match(l)]
    if len(rows) != 28:
        raise SystemExit(f"Expected 28 day rows in {roadmap}, found {len(rows)}")
    visual = visual_primers(visuals)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//AIML Crash Course//Study Plan//EN",
             "CALSCALE:GREGORIAN", "METHOD:PUBLISH"]
    for row in rows:
        c = cells(row)
        n = int(re.search(r"D(\d+)", c[0]).group(1))
        topic, read, dsa = strip_md(c[1]), strip_md(c[2]), strip_md(c[3])
        gems = ""
        if len(c) > 4:
            gems = "\nInterview gems: " + strip_md(re.sub(r"\*\*(.+?)\*\*", r"MUST: \1", c[4]))
        day = start + timedelta(days=n - 1)
        weekend = day.weekday() >= 5
        hh, mm = map(int, (weekend_start if weekend else weekday_start).split(":"))
        begin = datetime(day.year, day.month, day.day, hh, mm)
        end = begin + timedelta(minutes=weekend_min if weekend else weekday_min)
        short = re.split(r"[:.]", topic)[0]
        if len(short) > 60:
            short = short[:57] + "..."
        vis = f"\nVisual first: {visual[n]}" if n in visual else ""
        desc = f"Topic: {topic}\nRead: {read}\nDSA: {dsa}{vis}{gems}\n\n{LOOP}"
        lines += ["BEGIN:VEVENT",
                  f"UID:aiml-crash-d{n}-{start:%Y%m%d}@study-plan",
                  f"DTSTAMP:{stamp}",
                  f"DTSTART:{begin:%Y%m%dT%H%M%S}",
                  f"DTEND:{end:%Y%m%dT%H%M%S}",
                  ics_text(f"SUMMARY:AI/ML W{math.ceil(n / 7)} D{n} - {short}"),
                  ics_text(f"DESCRIPTION:{desc}"),
                  "BEGIN:VALARM", "ACTION:DISPLAY", "DESCRIPTION:Study block", "TRIGGER:-PT10M", "END:VALARM",
                  "END:VEVENT"]
    lines.append("END:VCALENDAR")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8", newline="") as f:
        f.write("\r\n".join(lines) + "\r\n")
    print(f"Wrote {len(rows)} events to {out_file} ({start:%a %Y-%m-%d} .. {start + timedelta(days=27):%a %Y-%m-%d})")
    return len(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=date.fromisoformat, default=date(2027, 1, 4), help="D1 date (a Monday), YYYY-MM-DD")
    p.add_argument("--weekday-start", default="19:00")
    p.add_argument("--weekend-start", default="10:00")
    p.add_argument("--weekday-minutes", type=int, default=60)
    p.add_argument("--weekend-minutes", type=int, default=150)
    p.add_argument("--roadmap", type=Path, default=ROOT / "roadmap" / "4-week-crash.md")
    p.add_argument("--visuals", type=Path, default=ROOT / "guides" / "visual-guides.md")
    p.add_argument("--out", type=Path, default=ROOT / "calendar" / "study-plan.ics")
    a = p.parse_args()
    build(a.start, a.weekday_start, a.weekend_start, a.weekday_minutes, a.weekend_minutes, a.roadmap, a.visuals, a.out)


if __name__ == "__main__":
    main()
