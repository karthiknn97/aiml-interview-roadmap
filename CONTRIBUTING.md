# Contributing

Thanks for helping make this better! The goal is a **small, high-signal** set of material, so quality beats quantity.

## Good contributions
- **Corrections:** a wrong formula, an outdated fact (e.g. a deprecated API) or a broken link. Use the *Correction* or *Broken link* issue form, or send a PR.
- **Better answers:** a clearer explanation, a missing follow-up, a sharper *Trap*.
- **New gems:** questions that separate strong candidates (traps, debugging scenarios, derivations, design trade-offs), not definitions.
- **Resources:** an open cheatsheet or visual explainer that beats what is already linked. Use the *Suggest a resource* form.

## Rules
1. **Link, don't copy.** Never commit third-party PDFs, images or copied text. Link to the original source.
2. **Write answers in your own words** and cite a source for every non-obvious claim.
3. **Keep the formats** so the Anki export keeps working:
   - Flashcards: `**Q:** …` then `**A:** …` on the next line, with a blank line between cards.
   - Gems: `### X-NN. Question` + `` `★★☆` `` + `` `type` ``, then the fields *Why it's asked:*, *Strong answer:*, *Follow-ups:*, *Trap:*, *Source:*.
4. Before opening a PR, run:

   ```bash
   python scripts/make_anki.py      # regenerate the Anki exports if you changed decks or gems
   python scripts/check_repo.py     # relative links, anchors and leak checks must pass
   ```

5. One topic per PR, with a short description of *why* the change helps.

## Licensing
By contributing you agree that content is licensed under [CC BY-SA 4.0](LICENSE) and code under [MIT](LICENSE-CODE).

Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).
