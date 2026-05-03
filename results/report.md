# Final Results - MOBCF-ADDLM

| Metric | Value |
| --- | --- |
| Accuracy | 99.80% |
| Precision | 99.75% |
| Recall | 99.80% |
| F-Score | 99.77% |
| MCC | 0.9915 |
| Processing Time | 10.68s |

## Selected Features (13/25)
pkts, mean, stddev, sum, spkts, dpkts, srate, drate, TnBPSrcIP, TnBPDstIP, TnP_PSrcIP, TnP_PDstIP, TnP_PerProto

## Baseline Comparison
| Model         |   Accuracy |   Precision |   Recall |   F1-Score |
|:--------------|-----------:|------------:|---------:|-----------:|
| MOBCF-ADDLM   |     0.998  |    0.997499 |   0.998  |   0.997747 |
| Random Forest |     0.9995 |    0.999002 |   0.9995 |   0.99925  |
| SVM           |     0.999  |    0.9985   |   0.999  |   0.99875  |
| KNN           |     0.999  |    0.9985   |   0.999  |   0.99875  |