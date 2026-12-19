### Corner detection

| photos | corners | n | median corner error | within 2 % of diagonal | within 5 % | IoU > 0.9 | mean IoU |
|---|---|---|---|---|---|---|---|
| distortion | classical | 184 | 96.25 % | 9.2% | 15.2% | 17.4% | 0.364 |
| distortion | learned (01 segnet) | 184 | 2.89 % | 31.5% | 78.3% | 90.2% | 0.940 |
| lightning | classical | 92 | 39.68 % | 5.4% | 10.9% | 22.8% | 0.567 |
| lightning | learned (01 segnet) | 92 | 1.31 % | 82.6% | 100.0% | 100.0% | 0.975 |
| all | classical | 276 | 82.27 % | 8.0% | 13.8% | 19.2% | 0.431 |
| all | learned (01 segnet) | 276 | 2.05 % | 48.6% | 85.5% | 93.5% | 0.952 |

### Date-of-birth OCR (Tesseract): digit accuracy / exact date

| photos | corners | raw | ISP (WB + flatten + CLAHE) | ISP + binarise |
|---|---|---|---|---|
| distortion | classical | 13.6% / 10.9% | 13.4% / 9.8% | 12.5% / 7.6% |
| distortion | learned (01 segnet) | 59.9% / 40.8% | 61.6% / 39.1% | 63.9% / 35.9% |
| distortion | ground truth | 79.9% / 58.2% | 83.2% / 62.0% | 78.0% / 48.9% |
| lightning | classical | 7.5% / 3.3% | 10.2% / 3.3% | 8.0% / 1.1% |
| lightning | learned (01 segnet) | 34.4% / 15.2% | 36.3% / 14.1% | 29.3% / 6.5% |
| lightning | ground truth | 33.4% / 15.2% | 37.1% / 16.3% | 30.3% / 6.5% |
| all | classical | 11.6% / 8.3% | 12.3% / 7.6% | 11.0% / 5.4% |
| all | learned (01 segnet) | 51.4% / 32.2% | 53.1% / 30.8% | 52.3% / 26.1% |
| all | ground truth | 64.4% / 43.8% | 67.9% / 46.7% | 62.1% / 34.8% |
