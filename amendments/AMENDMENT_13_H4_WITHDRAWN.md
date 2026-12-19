# Amendment 13 to PREREGISTRATION.md — H4 is withdrawn

**Date:** 2026-12-19. **Scope:** H4 (§6), both H4a and H4b. No other
hypothesis, test, threshold, α or correction changes.

**Transparency.** The author decided this after the canon results (block B)
and the chat-mode probe of the Mistral-Nemo pair (2026-08-24 and 08-27)
were seen. H4 has no result that could change: no H4 run exists.

---

## 1. The decision

H4 is not run. It is reported as withdrawn, with the reasons below, and the
paper states that every prompt in the study is raw file text with an
English or no instruction.

## 2. Why

**H4a, prompt language for the memorization tests.**
- Under the primary completion probe the prompt is rows of the file and
  nothing else, so there is nothing to translate (`AMENDMENT_6` §4).
- Under chat prompting, the only form left, the English runs of the
  Mistral-Nemo pair are non-zero on one cell each: Iris rows, 13 and 19 of
  142. Wine, Diabetes, Titanic and Adult are 0 for both models.
- The preregistered tests compare cells: McNemar over verdict flips, and
  Wilcoxon over per-cell rates with a 25% median drop. With one informative
  cell per model, neither test has anything to compare. This is the same
  limit that made the H1b Wilcoxon uncomputable (`RESULTS_CANON.md`) and H3
  untestable (`AMENDMENT_11`).

**H4b, wrapper language for few-shot classification.** It measures
accuracy on seen datasets, as H3 does. The seen sets are those of
`AMENDMENT_11` §1, so it has the same power problem.

## 3. What does not change

- H1, H1b, H2 and H2e, with their decision rules and Holm families.
- `AMENDMENT_10`: the GigaChat scope and prediction.
- `AMENDMENT_11`: H3 and the second fresh control.
- `AMENDMENT_12`: how sessions are packed.
