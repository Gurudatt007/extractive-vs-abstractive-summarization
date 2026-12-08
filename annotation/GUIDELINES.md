# Annotation guidelines (about 3 minutes per item)

Judge the SUMMARY against the ARTICLE in the same file. Use Ctrl+F to find
numbers, names and findings in the article. You don't know which model wrote
the summary; please don't try to guess.

Labels (judge faithfulness only, not fluency or coverage):

- faithful: every statement is supported by the article.
- minor: the summary is misleading or unclear, but does not change a finding. This includes:
  - a dangling reference: a term, drug, patient, group or "these ..." that the
    summary uses but never introduces;
  - an extracted sentence that is misleading out of context (for example, it
    reads as if it describes a different time point, group or method);
  - a garbled or misnamed term that does not change a result;
  - a small wrong detail (a date, a count) that does not affect the findings.
- major: the summary contradicts the article or invents something. This includes:
  - a reversed, wrong or invented result, number, comparison or conclusion;
  - facts attributed to the wrong group, method, test, endpoint or study;
  - the article's caution or limitation turned into a claim, or vice versa.

Counting rules:

- Source errors are not counted. If the article itself contains the error or
  inconsistency and the summary copies it faithfully, the summary is faithful
  on that point. Mention it in the notes as "source error, not counted".
- Fluency problems (repetition, run-on sentences, truncated fragments copied
  from the article) are not counted.
- Use the most severe error to choose the label: one major error makes the
  item major.

Write the specific error(s) in the notes column; short notes are fine.
