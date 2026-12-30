# Applied AI/ML Engineer Interview Roadmap

A free, structured plan for **Applied AI / ML Engineer** interviews: a day-by-day roadmap, 330+ high-signal interview questions with model answers, Anki flashcards, visual explainers, starter notebooks and a curated library of the best open cheatsheets.

[![CI](https://github.com/karthiknn97/aiml-interview-roadmap/actions/workflows/ci.yml/badge.svg)](https://github.com/karthiknn97/aiml-interview-roadmap/actions/workflows/ci.yml)
[![Content: CC BY-SA 4.0](https://img.shields.io/badge/content-CC%20BY--SA%204.0-lightgrey.svg)](LICENSE)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE-CODE)

**Covers:** math for AI · classical ML · deep learning · computer vision (incl. automotive perception) · NLP & LLMs · RAG, agents, orchestration, memory & evals · MLOps & ML system design · DSA / ML coding · behavioral

## What's inside

| | What | Size |
|---|---|---|
| 🗓️ | [**4-week crash roadmap**](roadmap/4-week-crash.md): 10 h/week, a daily table of topic → cheatsheet → DSA problem → interview questions | 28 days |
| 🧭 | [**20-week extended roadmap**](roadmap/20-week-extended.md): the deeper path, with a library map and a progress tracker | 20 weeks |
| 💎 | [**Interview gems**](interview-gems/README.md): trap questions, derivations, debugging scenarios and follow-ups, each with *why it's asked*, a strong answer, the trap and a source | 332 gems + 175 rapid-fire |
| 🃏 | [**Flashcards**](flashcards/README.md): the definitions you must say fluently, in 7 decks | 164 cards |
| 🎬 | [**Visual guides**](guides/visual-guides.md): a verified animation or interactive explainer for every day, plus the must-draw whiteboard diagrams | 28 days + 25 diagrams |
| 👁️ | [**Modern computer vision cheatsheet**](guides/modern-computer-vision.md): backbones, ViT/Swin, YOLO, the DETR family, RTMDet/RTMPose, SAM 1–3, DINO/MAE/JEPA, CLIP/VLMs, BEV/3D and deployment, plus quick-fire answers | 12 sections |
| 🤖 | [**LLMs and agents cheatsheet**](guides/llms-and-agents.md): transformer internals, numbers to know, LoRA/DPO/GRPO, serving, RAG, evals, agent patterns, MCP/A2A, orchestration, harnesses, context engineering, memory and security, plus quick-fire answers | 15 sections |
| 🧪 | [**Notebooks**](notebooks/README.md): weekly from-scratch exercises with asserts, plus solutions | 4 + 4 |
| 📚 | [**Cheatsheet library**](resources/cheatsheet-library.md): Stanford/MIT cheatsheets plus ~330 open sheets and key papers, grouped by topic and linked to the original source | ~330 links |
| 📅 | [**Calendar**](calendar/study-plan.ics): import the whole plan into Outlook, Google or Apple Calendar | 28 events |
| 📝 | [**Gap log template**](templates/gap-log.md): track what you fumble and re-test it | |

## How to use it (the daily loop)

1. **Pick a plan.** Already shipped ML models? Use the [4-week crash roadmap](roadmap/4-week-crash.md). Building foundations? Use the [20-week roadmap](roadmap/20-week-extended.md).
2. **Each weekday (≈1 h):**
   1. One DSA problem, timeboxed (≈20 min).
   2. Watch the day's *Primary* [visual](guides/visual-guides.md), then sketch it from memory (≈10 min).
   3. Skim the linked cheatsheet for formulas only (≈5 min).
   4. Drill the day's **bold** [interview gems](interview-gems/README.md) out loud (≈4 min each).
3. **Weekends (2 × 2.5 h):** build the week's [notebook](notebooks/README.md), review flashcards, do a mock.
4. **Log every hesitation** in your [gap log](templates/gap-log.md) and re-test it on Sunday.
5. Short on time? Do the [Top 50 must-drill gems](interview-gems/README.md#top-50-must-drill-if-you-only-have-time-for-these).

## Anki and calendar

- **Anki:** File → Import → pick a `.tsv` from [`flashcards/anki/`](flashcards/anki) or [`interview-gems/anki/`](interview-gems/anki) → Type *Basic*, separator *Tab*, *Allow HTML* on. The `all-*.tsv` files hold every card. Tags such as `gems::debug`, `gems::level-3` or `aiml::computer-vision` let you filter sessions.
- **Calendar:** import [`calendar/study-plan.ics`](calendar/study-plan.ics) (starts Mon 2027-01-04). For your own start date and times:

  ```bash
  python scripts/make_calendar.py --start 2027-03-01 --weekday-start 06:30 --weekend-start 09:00
  ```

- After editing any deck or gem file, regenerate the Anki files with `python scripts/make_anki.py`.

The scripts need only Python 3.9+ (standard library). The notebooks need `pip install numpy scipy scikit-learn torch matplotlib jupyter`.

## Repository layout

```text
roadmap/            4-week crash plan and 20-week extended plan
interview-gems/     8 topic files of interview questions + anki/ exports
flashcards/         7 flashcard decks + anki/ exports
guides/             visual-first guide, modern computer vision and LLMs-and-agents cheatsheets
notebooks/          weekly starter notebooks + solutions/
resources/          cheatsheet library, AI-engineering cheat-sheet index, online references
templates/          gap log
calendar/           .ics study calendar
scripts/            make_anki.py, make_calendar.py, check_repo.py (link and leak checks)
```

## Notes

- **Third-party material is linked, not copied.** Every cheatsheet stays with its authors; see the [library](resources/cheatsheet-library.md) and follow each source's licence.
- A few roadmap cells mention *"Interview Handbook ch. X"*. That is the paid *Language Models Interview Handbook* (L. Siagian). It is optional; the gems cover the same ground.
- Facts were checked against the linked sources (links verified Dec 2026), but ML moves fast. Found something wrong or outdated? Please [open an issue](https://github.com/karthiknn97/aiml-interview-roadmap/issues/new/choose).
- **AI-assisted:** the material was researched, drafted and fact-checked with the help of AI tools, then reviewed by the maintainer.

## Contributing

Corrections, better explanations and new high-signal questions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

## Credits

Thanks to the authors of the open material this plan builds on, especially Afshine and Shervine Amidi (Stanford/MIT cheatsheets), Rohit Ghumare (*AI Engineering from Scratch*), Yangshun Tay (*Tech Interview Handbook*), Chip Huyen, and everyone linked in the [library](resources/cheatsheet-library.md), the [visual guides](guides/visual-guides.md) and the gem sources.

## License

- Content (Markdown, flashcards, Anki exports, calendar): [CC BY-SA 4.0](LICENSE).
- Code (`scripts/` and code cells in `notebooks/`): [MIT](LICENSE-CODE).

If this helps you, a ⭐ helps others find it. Good luck with your interviews!
