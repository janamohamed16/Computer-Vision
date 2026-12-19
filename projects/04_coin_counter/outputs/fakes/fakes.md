Design CNN (greyscale) names the denomination of 84.5% of the genuine test coins.

Genuine euro test coins: 220. Thresholds flag 5% of genuine train-group coins (on the test groups they flag: confidence 0.5%, neighbours 1.4%, colour 3.6%, size 3.6%, combined 1.8%).

| test | coins | confidence: caught (AUROC) | neighbours: caught (AUROC) | colour: caught (AUROC) | size: caught (AUROC) | combined: caught (AUROC) |
|---|---|---|---|---|---|---|
| foreign: Indonesian rupiah | 396 | 19% (0.82) | 6% (0.85) | 83% (0.97) | - | 49% (0.97) |
| unseen euro denomination (mean of 8; threshold from the known test coins) | 220 | 21% (0.76) | 21% (0.76) | 13% (0.56) | 31% (0.81) | 15% (0.69) |
| fake: copper coin plated gold | 81 | 1% (0.58) | 1% (0.57) | 15% (0.90) | 0% (0.48) | 5% (0.90) |
| fake: gold coin plated copper | 96 | 1% (0.51) | 2% (0.52) | 1% (0.77) | 8% (0.53) | 1% (0.76) |
| fake: nickel-plated (no colour) | 220 | 0% (0.50) | 1% (0.50) | 63% (0.92) | 4% (0.50) | 44% (0.92) |
| fake: hue shifted 20 degrees | 220 | 0% (0.50) | 1% (0.50) | 66% (0.91) | 4% (0.49) | 57% (0.91) |
| fake: cast copy (soft relief) | 220 | 10% (0.85) | 17% (0.96) | 19% (0.75) | 6% (0.68) | 13% (0.89) |
| fake: 10% too big | 220 | 0% (0.50) | 1% (0.50) | 4% (0.50) | 8% (0.76) | 2% (0.50) |
| fake: 10% too small | 220 | 0% (0.50) | 1% (0.50) | 4% (0.50) | 2% (0.74) | 2% (0.50) |

Unseen euro denomination, one at a time (combined score):

| left out | coins | caught | AUROC |
|---|---|---|---|
| 10_cent | 35 | 43% | 0.90 |
| 1_cent | 22 | 0% | 0.44 |
| 1_euro | 24 | 29% | 0.84 |
| 20_cent | 25 | 4% | 0.64 |
| 2_cent | 24 | 0% | 0.70 |
| 2_euro | 19 | 21% | 0.78 |
| 50_cent | 36 | 17% | 0.63 |
| 5_cent | 35 | 9% | 0.57 |

Rupiah coins caught (combined): five_hundred_rupiah 42%, one_hundred_rupiah 66%, one_thousand_rupiah 33%, two_hundred_rupiah 72%
Named as (if not flagged): 10_cent 128, 1_cent 45, 1_euro 36, 20_cent 72, 2_cent 2, 50_cent 109, 5_cent 4
