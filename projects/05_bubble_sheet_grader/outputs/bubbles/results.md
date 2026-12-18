Real scanned ballot bubbles: trained on 42,679 crops, tested on the separate 10,652.

| decider | accuracy | AUC | empty | filled | pen rest | check | cross | straight scribble | random scribble |
|---|---|---|---|---|---|---|---|---|---|
| fill-ratio (fixed 0.45) | 87.0% | 0.984 | 100.0% | 99.9% | 100.0% | 1.6% | 5.7% | 98.7% | 96.9% |
| fill-ratio (tuned 0.08) | 94.0% | 0.984 | 98.4% | 100.0% | 98.9% | 74.5% | 47.8% | 100.0% | 100.0% |
| features + GBM | 98.7% | 0.999 | 99.8% | 100.0% | 97.0% | 96.7% | 88.2% | 100.0% | 100.0% |
| CNN | 99.3% | 1.000 | 100.0% | 100.0% | 100.0% | 97.3% | 92.7% | 100.0% | 100.0% |

grader.py's review flag (fill ratio between 0.15 and 0.45) sends 4.0% of bubbles to a human; on the rest the fixed rule is 90.5% right. Flagged share per type: empty 0%, filled 0%, pen rest 0%, check 38%, cross 17%, straight scribble 1%, random scribble 3%.
