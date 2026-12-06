# Error analysis

## Shark Tank deal prediction

This analysis documents the seven issues recorded in `mistakes.md`. I classified an issue as **major** if it overstated the evidence for a verification claim, blocked the workflow, or would have prevented a planned verification step. I classified issues with a limited effect on a check or the order of work as **minor**. For proposals I corrected before execution, I report what could have happened as well as what actually happened.

## Major issues

### 1. Manual verification was overstated

In `data/README.md`, OpenCode marked several dataset claims as manually verified after I gave a general confirmation. When I reviewed those labels, I identified the three checks I had actually done: 1,485 nonblank `pitch_id` values, 124 records in seasons 16–17, and four records missing both requested investment and offered equity. Claims such as ID uniqueness and the split counts had been given stronger status than my checks supported. The correction restricted the manual verification label to those three facts and marked other facts as agent-reported or calculated, as appropriate. The error affected the evidence reported for the dataset description.

### 2. The split check compared different sets of pitches

The check in `src/05_extract_training_outcomes.py` compared 1,485 source IDs with the frozen map of 1,361 eligible pitches. It flagged 124 extra IDs and stopped before extracting the training outcomes. Inspecting the extra IDs showed that they all belonged to seasons 16–17, outside the study’s seasons 1–15. The corrected check applied the eligibility rules before comparing the two ID sets. The original check had blocked extraction even though the difference was expected.

### 5. The proposed outcome join omitted season and episode

Before approving the supervised join, I compared the proposed output columns with the checks planned for the next steps. The proposal kept `pitch_id` and `Got Deal` but omitted `Season Number` and `Episode Number`. That would have left the joined file without the source fields needed to verify each pitch’s season and group pitches by episode for the bootstrap. OpenCode kept both fields before executing the join. The corrected run checked the pitch-level season matches and confirmed 68 distinct season–episode pairs. The original proposal was caught before it affected any file or result.

## Minor issues

| Log entry | How it was identified | Correction and impact |
|---|---|---|
| **3. The Brier cross-check tolerance was too strict** | `src/08_evaluate_final.py` passed 60 of 61 checks. The panel Brier cross-check differed by about 0.00000117. Reviewing the calculations showed that the main score used the mean of the saved judge probabilities, while the cross-check used the saved panel probability rounded to four decimal places. | The verification used separate tolerances for the row-by-row check and the check based on rounded probabilities. The difference was consistent with rounding. The reported score was unaffected. |
| **4. Matching missing values were flagged in the outcome provenance check** | An initial comparison in `src/10_check_outcome_provenance.py` flagged four positions in `Got Deal` and 571 in `Total Deal Amount`. A direct DataFrame comparison passed. Inspection showed that the flagged positions had missing values in both copies. | The row-by-row comparison was revised to handle matching missing values as equal. This resolved the false warning about differences between the outcome sources. |
| **6. The bootstrap was proposed during the scoring step** | I reviewed the proposed Step 3 outputs and saw a bootstrap table that belonged to Step 4. | OpenCode removed it before scoring, and I reviewed the bootstrap separately. The correction preserved the order in which I reviewed the outputs. The final scores were unaffected. |
| **7. The proposal recalculated saved logistic regression classes** | I compared the proposed scoring rules with my instructions and saw that OpenCode planned to reconstruct classes from saved probabilities. | OpenCode used the saved classes for scoring. A consistency check found zero differences out of 270 between the saved classes and the recalculated classes. This was a change to the proposed scoring procedure with no effect on accuracy. |

## What the workflow comparison showed

The autonomous evaluation and the supervised repeat used the same saved predictions. Their six final tables had identical analytic counts and decimal values that agreed to 12 places. The autonomous run had already produced the same scores before I intervened in the supervised repeat. Review helped me catch proposed steps that would have skipped a needed field or departed from the agreed procedure. The comparison shows that the evaluation reproduced the results from saved predictions. A separate set of judge calls would be needed to assess how much the predictions vary between runs.
