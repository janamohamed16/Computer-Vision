Test split: 852 photos of 413 fruits (no fruit appears in two splits).

| grader | accuracy | balanced acc. | macro-F1 |
|---|---|---|---|
| size rule (2 cut-offs on diameter) | 0.590 | 0.637 | 0.539 |
| spoilage detector + size rule | 0.865 | 0.860 | 0.858 |
| gradient boosting, 19 hand features | 0.965 | 0.962 | 0.963 |
| CNN (resnet18), full photo | 0.996 | 0.996 | 0.996 |
| CNN (resnet18), background hidden | 0.951 | 0.949 | 0.948 |

Size rule on good fruit only (Small / Medium / Large): accuracy 0.845, cut-offs 45.8 px and 57.8 px.
Spoilage detector: AUC 0.998, sensitivity 0.992, specificity 0.961.
Same gradient boosting on a random split (fruits leak across splits): 0.980 vs 0.965 grouped.

Shortcut check (gradient boosting, test accuracy): background corners only 0.977, fruit shape only 0.730, fruit colour only 0.907.
