# Standing instructions for the agent

Starter rules (from the project brief), plus new rules added whenever you make a mistake that should not be repeated.

## Rules

- Follow the course brief and the agreed research design in `plan.md`.
- Never modify anything in `data/raw/`; preserve the raw data and document any change you make to the data.
- Keep outcomes and post-decision information out of prediction inputs (no leakage: nothing the judges did or knew after the pitch may enter the features).
- Verify important calculations (recompute key numbers a second way before reporting them).
- Use V only for a claim the user has explicitly checked and dated; label everything else A (agent-reported) or C (calculated). A blanket confirmation does not verify unlisted claims.
- After every filter, merge or drop, print the number of rows and the reason.
- Keep `Season Number` and `Episode Number` from the outcome source in the joined scoring frame; verify each pitch's source season against the frozen split and check for missing episodes before scoring.
- Keep each approved step to its own scope; do not add later-step analyses such as the paired bootstrap to an earlier step without approval.
- Use the saved class labels specified for each method; do not recompute them from probabilities for scoring. If labels are recomputed for verification, label that as a consistency check.
- When comparing a filtered dataset to a frozen reference, apply the same filters to both sides before comparing sets or counts.
- Every number in a write-up comes from a file in `results/`; name the script that made it.
- Follow `plan.md`. Ask before changing anything in it, and list every analysis choice you make.
- Fix random seeds, and log the prompt, output and model name of every model call.
- No causal claims unless the design supports them. Say "I am not sure" when you are not.

## Data dictionary and access separation

- `data/README.md` is the data dictionary; preparation and evaluation sessions must consult it before using any column.
- Never guess undocumented definitions, units, codes or missing-value conventions; mark them unverified and ask.
- During documentation, do not read data or outcomes.
- Naming a column in the dictionary does not authorise sending its values to a hosted model; identifying fields stay local.
- Run prediction sessions separately, with sanitised inputs only: no raw datasets, answer files, identifying information or browsing. Save predictions before joining outcomes.

## After completing each meaningful task

- Update `plan.md` with completed work, confirmed decisions and unresolved issues.
- Update `mistakes.md` when a genuine failure occurs. Record what went wrong, how it was detected, the correction and the lesson.
- Never invent data, results or mistakes, or claim that unexecuted checks passed.
- Ask before changing the agreed research design.

## Project layout (tokens in your context — respect it)

    my-analysis/
    ├── AGENTS.md       standing instructions for the agent (this file)
    ├── plan.md         the question, the theory, and the test
    ├── data/README.md  data dictionary — columns, units, coding, roles
    ├── data/raw/       the dataset exactly as given; never edited
    ├── data/derived/   everything the code makes from it
    ├── src/            code, numbered in the order it runs (01_..., 02_..., ...)
    ├── results/        every table and figure, each made by one script
    └── mistakes.md     where the agent went wrong, and how it was found out
