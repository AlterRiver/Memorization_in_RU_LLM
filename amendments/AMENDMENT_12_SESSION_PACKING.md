# Amendment 12 to PREREGISTRATION.md — a session may queue more work than its ceiling

**Date:** 2026-12-19. **Scope:** how hosted sessions are assembled
(`AMENDMENT_10` §2–3). No hypothesis, test, prompt, threshold, α, correction
or cell list changes. Nothing here can change a number: it decides only in
which session a cell is measured.

**Transparency.** Written after session G1b was scored for its timing (it ran
7 h 02 min against 11.0 h by the conservative figure) and before any of its
verdicts was computed.

---

## 1. What changes

`AMENDMENT_10` §3 assembled each session from whole runs whose conservative
prices sum to no more than 11 hours per card. G1b ran at 0.64 of that figure
overall (0.59–0.95 per cell), so a session planned that way leaves about a
third of the card's time unused.

From session G2 on:
- **The queue may hold more than two cards can finish.** Runs are listed in
  priority order. The first card to come free takes the next run.
- **A run does not start if its main cells could no longer finish**
  (`--start-before-hours`, set per run from its conservative price). This
  saves a download and a float16 conversion that would measure nothing.
- **A cell starts only if its conservative price ends before 11.5 hours of
  session** (`--finish-by-hours`, unchanged from `AMENDMENT_10` §2). This is
  the rule that keeps the host's 12-hour limit from cutting a cell off.
- **What is not reached is listed as not started**, with its reason, in the
  results file or the run log. It runs in the next session with the same
  command and `--resume`.

## 2. Why it is safe

The only risk of a fuller queue is a cell cut off by the host. The cell
guard of `AMENDMENT_10` §2 prevents that by itself, cell by cell, from the
same conservative price every session has been planned with. No run
replayed against that price has exceeded it: the worst of the 48 runs
through session B7 was 0.94 (`LOG.md`, 2026-10-29), and G1b's cells ran at
0.59–0.95 of it.

## 3. What does not change

- The cells GigaChat runs and those it does not (`AMENDMENT_10` §3), and the
  prediction of `AMENDMENT_10` §4.
- Every guard: `--stop-after-hours 10.5`, `--finish-by-hours 11.5`,
  `--stop-if-malformed`.
- H4 is still the author's decision (`AMENDMENT_11` §3). It will be recorded
  in the next amendment, `AMENDMENT_13`.
