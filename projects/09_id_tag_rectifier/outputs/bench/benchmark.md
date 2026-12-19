### Corner detection

| photos | n | median corner error | within 2 % of diagonal | within 5 % | IoU > 0.9 | mean IoU |
|---|---|---|---|---|---|---|
| distortion | 184 | 96.25 % | 9.2% | 15.2% | 17.4% | 0.364 |
| lightning | 92 | 39.68 % | 5.4% | 10.9% | 22.8% | 0.567 |
| all | 276 | 82.27 % | 8.0% | 13.8% | 19.2% | 0.431 |

### Date-of-birth OCR (Tesseract): digit accuracy / exact date

| photos | corners | raw | ISP (WB + flatten + CLAHE) | ISP + binarise |
|---|---|---|---|---|
| distortion | auto | 13.6% / 10.9% | 13.4% / 9.8% | 12.5% / 7.6% |
| distortion | ground truth | 79.9% / 58.2% | 83.2% / 62.0% | 78.0% / 48.9% |
| lightning | auto | 7.5% / 3.3% | 10.2% / 3.3% | 8.0% / 1.1% |
| lightning | ground truth | 33.4% / 15.2% | 37.1% / 16.3% | 30.3% / 6.5% |
| all | auto | 11.6% / 8.3% | 12.3% / 7.6% | 11.0% / 5.4% |
| all | ground truth | 64.4% / 43.8% | 67.9% / 46.7% | 62.1% / 34.8% |
