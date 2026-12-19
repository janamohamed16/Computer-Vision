# 05 · Automated Bubble-Sheet Exam Grader

Grades photographed multiple-choice sheets and produces per-student scores
and item analysis (`grader.py`). Its core decision, *is this bubble
marked?*, is tested on **10,652 real scanned bubbles** (`bubbles.py`); the
full-sheet pipeline is tested on generated sheets further down.

## Results: the mark decision on real scans (`bubbles.py`)

**Data.** UConn VoterCenter "Voting Bubbles with Marginal Marks" (Zenodo,
2026): 40x50 crops of oval bubbles from real Connecticut ballots, printed and
scanned again (laser printer + Fujitsu document scanner). Empty and filled
bubbles are real voter marks; checks, crosses, scribbles and pen rests (a dot
where the pen rested) were drawn onto blank bubbles before printing. Labels
follow election rules: check, cross and scribbles count as marked, a pen rest
does not. Train 42,679 crops, test the separate validation set of 10,652.
(A labelled set of real exam sheets exists, but its download page blocks
automated access, so ballots stand in for exams: same oval bubbles, same
scanning.)

Real scanned ballot bubbles: trained on 42,679 crops, tested on the separate 10,652.

| decider | accuracy | AUC | empty | filled | pen rest | check | cross | straight scribble | random scribble |
|---|---|---|---|---|---|---|---|---|---|
| fill-ratio (fixed 0.45) | 87.0% | 0.984 | 100.0% | 99.9% | 100.0% | 1.6% | 5.7% | 98.7% | 96.9% |
| fill-ratio (tuned 0.08) | 94.0% | 0.984 | 98.4% | 100.0% | 98.9% | 74.5% | 47.8% | 100.0% | 100.0% |
| features + GBM | 98.7% | 0.999 | 99.8% | 100.0% | 97.0% | 96.7% | 88.2% | 100.0% | 100.0% |
| CNN | 99.3% | 1.000 | 100.0% | 100.0% | 100.0% | 97.3% | 92.7% | 100.0% | 100.0% |

grader.py's review flag (fill ratio between 0.15 and 0.45) sends 4.0% of bubbles to a human; on the rest the fixed rule is 90.5% right. Flagged share per type: empty 0%, filled 0%, pen rest 0%, check 38%, cross 17%, straight scribble 1%, random scribble 3%.

| Test crops per mark type (rows: empty, filled, pen rest, check, cross, straight, random scribble) | Fill ratio per mark type |
|---|---|
| <img src="outputs/bubbles/examples_by_type.png" width="400"> | <img src="outputs/bubbles/fill_ratio_by_type.png" width="440"> |

The first 16 CNN errors (all checks; faint crosses make up the rest):

<img src="outputs/bubbles/cnn_errors.png" width="820">

**Findings**

* **The fill-ratio rule is right where students follow the instructions**:
  empty, filled, pen-rest and scribbled bubbles are 97 to 100% correct
  with the shipped threshold (0.45), on a real scanner, with no training.
* **It fails on checks and crosses** (2% and 6%): a thin stroke darkens
  only 5 to 25% of the interior. Lowering the threshold to 0.08 (tuned on
  the training crops) catches 75% of checks but starts to misread empty
  bubbles and pen rests. A single darkness number cannot separate "a thin
  deliberate stroke" from "a dot or smudge".
* **The review flag does its job**: 38% of checks and 17% of crosses land
  between 0.15 and 0.45 and go to a human, against 0% of empty or filled
  bubbles. Only 4% of all bubbles need a look.
* **Learned deciders close the gap**: 10 hand features + gradient boosting
  98.7%, a small CNN (about 60k weights, 5 min on a CPU) 99.3%. Remaining
  errors are faint checks and crosses on grey scans, which a human would also squint
  at. The CNN is saved as `outputs/bubbles/bubble_cnn.pt` (fp16); swapping it
  in for `fill_ratio` in `grader.py` is the natural next step if your
  students do not fill bubbles completely.

```bash
pip install -r requirements.txt
python get_data.py                       # 686 MB from Zenodo, keeps the scanned (post-print) crops
python bubbles.py -o outputs/bubbles     # about 8 min on 2 CPU cores
```

## Erased-and-changed answers (`erasures.py`)

A student who erases an answer and fills a different bubble leaves a faint
smudge in the first one. Each bubble is sorted into **empty / marked / erased**,
and a question is flagged when it has one marked bubble plus an erased one.

**Data.** No public set labels real erasures, so erasures are made from the
real UConn scans above: a real filled bubble is blended back towards a real
empty one, leaving 12–45% of the ink in an uneven eraser-shaped patch, then
blurred and given scanner noise. Every other class (empty, filled, checks,
crosses, pen rests, scribbles) is the real scan. To check that the model did not
just learn my eraser, a second test set uses a different eraser (finer mask,
5–60% residue, more blur, no noise) that the model never saw.

| Decider | Erased bubbles found | Bubbles called erased that are | Checks read as erased | Crosses read as erased | Changed questions flagged | Unchanged questions flagged |
|---|---|---|---|---|---|---|
| Fill band (15–45% dark = erased) | 18.4% | 46.5% | 38.1% | 17.1% | 12.7% | 0.2% |
| 3-class CNN | **99.7%** | **99.8%** | 0% | 0% | **98.2%** | 0.3% |
| Fill band, different eraser | 32.2% | 60.3% | 38.1% | 17.1% | 22.9% | 0.2% |
| CNN, different eraser | 98.9% | 99.8% | 0% | 0% | 97.5% | 0.3% |

Question-level numbers come from 10,000 simulated 5-option questions.

* A fill threshold can't do this. Light checks and crosses have the same
  amount of ink as an erasure, so the band confuses them, and most erasures
  are lighter or darker than any single band. The CNN uses the *shape*:
  an erasure is a smeared oval, while a check is a sharp stroke.
* **Caveat:** these erasures are synthetic, built from real scans. Real
  erasers (and pencil vs pen) will differ, so read 99% as "the signal is
  clearly there", not as a field accuracy. Before trusting it, label a few
  hundred real erased bubbles from your own sheets and retrain.

![erasure examples](outputs/erasures/examples.png)

*Rows: filled, check, pen rest, synthetic erasure.*

## Copying between students (`copying.py`)

Two students who share many answers are not proof of copying: strong
students share right answers. What gives copying away is sharing the *same
wrong answers*, especially unpopular ones. `copying.py` scores every pair with
a generalized-binomial index: for each question it estimates how likely an
honest student of the same ability (score quintile) is to pick the source's
option, then measures how far the actual number of matches is above that
expectation (a z-score).

**Data.** Real responses of **600 students × 32 items** (the SAT12 test,
shipped with the R package `mirt` on CRAN, with its answer key). For the test,
30 students are turned into copiers who take 20–70% of their answers from a
random classmate. This is repeated 20 times.

| Copied | Caught by copying index, screening | Caught by identical-answer count, screening | Caught by index, strict | True source ranked first |
|---|---|---|---|---|
| 20% of answers | 6% | 0% | 0% | 11% |
| 30% | 32% | 1% | 1% | 37% |
| 50% | **78%** | 5% | 10% | 79% |
| 70% | **94%** | 29% | 46% | 95% |

* **Screening** flags 1 pair in 1,000. In a 600-student exam that is about
  178 innocent pairs to look at (180,000 pairs in total). In a class of 40
  it is under one innocent pair per exam.
* **Strict** flags only pairs above every pair seen in the real, clean class
  (about 0.2 false flags per exam), and catches only heavy copying.
* Counting identical answers almost never works: to keep innocent flags at
  1 in 1,000 the count must reach 27 of 32, because honest strong students
  match on most items anyway.
* The **source** of a copier (who they copied from) is the top-ranked partner
  in 79% of cases at 50% copying, which is what the proctor actually needs.
* An index is evidence to check seating plans against, never proof by itself.

![copying index](outputs/copying/copying_index.png)

### Run

```bash
python copying.py --get-data                # SAT12 from the mirt package on CRAN (needs pyreadr)
python copying.py
python copying.py --answers my_class.csv --key 1,4,5,2,...   # your own exam: prints the top suspicious pairs
python erasures.py                          # needs the UConn crops from get_data.py
```

## Full sheets (`grader.py`, generated sheets)

### Pipeline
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

### Run
```bash
python template.py --questions 30 --choices 5 -o sheet.png      # print at 100 %
python grader.py scans/ --key key.txt --layout sheet.json -o outputs/
python demo.py                                                  # 12 simulated students
```

### Results (synthetic data)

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

### Your data
Print the template, have 10-20 volunteers fill it (pen and pencil, some
deliberate double marks and erasures), photograph with different phones.
Report reading accuracy, how many flags were raised and how many were real
problems. A natural next step is a student-ID bubble grid on the template.
