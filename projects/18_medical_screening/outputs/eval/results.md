Test set: 554 photos. ROC-AUC 0.994 (val 0.991).

| threshold (chosen on val) | t | sensitivity | specificity | precision (abnormal) | accuracy | balanced acc. |
|---|---|---|---|---|---|---|
| default 0.5 | 0.50 | 0.950 | 0.978 | 0.978 | 0.964 | 0.964 |
| Youden (val) | 0.23 | 0.965 | 0.971 | 0.971 | 0.968 | 0.968 |
| sensitivity 95% (val) | 0.55 | 0.947 | 0.978 | 0.978 | 0.962 | 0.962 |

Recall by severity grade (test):

| threshold | grade 1 (n=56) | grade 2 (n=151) | grade 3 (n=30) | grade 4 (n=45) | grade 0 specificity |
|---|---|---|---|---|---|
| default 0.5 | 0.91 | 0.95 | 1.00 | 0.98 | 0.98 |
| Youden (val) | 0.95 | 0.96 | 1.00 | 0.98 | 0.97 |
| sensitivity 95% (val) | 0.91 | 0.94 | 1.00 | 0.98 | 0.98 |
