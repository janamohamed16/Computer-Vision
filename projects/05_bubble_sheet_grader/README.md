# 05 · Automated Bubble-Sheet Exam Grader

Grades photographed multiple-choice sheets and produces per-student scores
and item analysis.

## Pipeline
1. `template.py` renders a printable A4 sheet (4 solid corner markers,
   N questions x K choices, 1-4 columns) and saves its layout as JSON.
2. `grader.py`: find the **4 corner markers** (solid squares) → **homography**
   onto the template → adaptive threshold → **bubble contours** snapped to the
   template slots (corrects small misalignment).
3. **Fill ratio** per bubble: interior darkness relative to the surrounding
   paper (grey levels, so light pencil marks and erasures stay measurable).
4. Decision per question with **flags for manual review** (stretch goal):
   `blank`, `multiple` (two clear marks: not graded), `ambiguous`
   (one mark plus a faint one, or only a faint mark).
5. Score vs the answer key, `scores.csv`, graded overlay images.
6. **Item analysis**: facility (share correct), discrimination
   (upper 27 % minus lower 27 %), counts per choice → `item_analysis.csv`.

## Run
```bash
python template.py --questions 30 --choices 5 -o sheet.png      # print at 100 %
python grader.py scans/ --key key.txt --layout sheet.json -o outputs/
python demo.py                                                  # 12 simulated students
```

## Results (synthetic data)

12 sheets photographed at an angle with uneven light: every unflagged
answer read correctly (358/358); the double mark and the erasure were flagged.

| Photographed sheet | Graded sheet (flagged question in review colour) |
|---|---|
| <img src="outputs/scans/student_05.jpg" width="420"> | <img src="outputs/student_05_graded.jpg" width="420"> |

Console output of `python demo.py`:

```text
student_00: 13/30
student_01: 24/30
student_02: 27/30
student_03: 15/30
student_04: 22/30
student_05: 25/30  REVIEW q[4]
student_06: 25/30
student_07: 21/30
student_08: 26/30  REVIEW q[8]
student_09: 26/30
student_10: 22/30
student_11: 27/30
-> outputs/scores.csv, outputs/item_analysis.csv
bubble reading accuracy on unflagged questions: 358/358
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt), [`scores.csv`](outputs/scores.csv), [`item_analysis.csv`](outputs/item_analysis.csv), [`blank_sheet.png`](outputs/blank_sheet.png). Re-running `python demo.py` regenerates all of them.

## Your data
Print the template, have 10-20 volunteers fill it (pen and pencil, some
deliberate double marks and erasures), photograph with different phones.
Report reading accuracy, how many flags were raised and how many were real
problems. A natural next step is a student-ID bubble grid on the template.
