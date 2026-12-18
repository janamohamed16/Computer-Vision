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

## Synthetic results
12 sheets photographed at an angle with uneven light: every unflagged
answer read correctly (358/358); the double mark and the erasure were flagged.

## Your data
Print the template, have 10-20 volunteers fill it (pen and pencil, some
deliberate double marks and erasures), photograph with different phones.
Report reading accuracy, how many flags were raised and how many were real
problems. A natural next step is a student-ID bubble grid on the template.
