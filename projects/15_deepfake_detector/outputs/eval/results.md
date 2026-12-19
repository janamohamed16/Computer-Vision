| level | n | ROC-AUC | balanced accuracy (threshold from validation) |
|---|---|---|---|
| frame | 2317 | 0.859 | 76.8% |
| video (mean of 10 frames) | 232 | 0.901 | 80.6% |

| test videos | caught / passed | video AUC vs originals |
|---|---|---|
| original (real) | 95% passed as real | - |
| Deepfakes | 86% caught | 0.962 |
| Face2Face | 63% caught | 0.895 |
| FaceSwap | 58% caught | 0.876 |
| NeuralTextures | 58% caught | 0.872 |

Frozen ImageNet features + logistic head, frame AUC per method (test identities):

| trained on | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|
| all four methods | 0.741 | 0.671 | 0.622 | 0.629 |
| Deepfakes + Face2Face only | 0.775 | 0.714 | 0.541 | 0.599 |
