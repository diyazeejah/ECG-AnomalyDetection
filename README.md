# ECG anomaly detection with a Conv1D autoencoder

A small PyTorch autoencoder that learns what normal heartbeats look like, then flags beats it cannot reconstruct well. It is trained on normal beats only, so it needs no examples of each abnormality.

This was my final lab assessment for AI in Healthcare at NUST, Islamabad (December 2026).

![Input and reconstruction for a normal and an anomalous beat](images/reconstructions.png)

## Results

Evaluated on the 4,500 beats of the official ECG5000 test split:

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.961 | 0.935 | 0.974 | 0.954 | 0.981 |

The overall recall hides weaker detection of the rarer classes:

| Original class | Test beats | Missed | Miss rate |
|---|---|---|---|
| 2 | 1,590 | 14 | 0.9% |
| 3 | 86 | 7 | 8.1% |
| 4 | 175 | 23 | 13.1% |
| 5 | 22 | 4 | 18.2% |

## Method

1. **Labels:** class 1 is normal; classes 2 to 5 are grouped as anomalies.
2. **Split:** the 500 official training beats are split 80/20 into training and validation sets. The test set is untouched until the final evaluation.
3. **Scaling:** the scaler is fitted on normal training beats only, to avoid leakage.
4. **Model:** a Conv1D encoder compresses each 140-point beat to 16 values, and a decoder rebuilds it (42,385 parameters).
5. **Training:** 5 epochs on 234 normal beats, using MSE loss and Adam.
6. **Threshold:** the 95th percentile of reconstruction error on normal validation beats.

## Limitations

- **One patient:** ECG5000 comes from a single ECG recording, so the training and test beats belong to the same person. These results say nothing about performance on new patients.
- **Small threshold sample:** the threshold rests on 58 normal validation beats, so a few values can shift it.
- **Not a diagnosis:** a high error only means a beat looks unlike the normal ones. Noise or electrode movement can cause it too.

The most useful next step would be testing on recordings from other patients.

## Run it

```bash
pip install -r requirements.txt
```

1. Download ECG5000 from the [UCR/UEA archive](https://www.timeseriesclassification.com/description.php?Dataset=ECG5000) and place `ECG5000_TRAIN.txt` and `ECG5000_TEST.txt` in this folder.
2. Run `python prepare_data.py` to create `ecg5000.npz`.
3. Open `ecg_autoencoder.ipynb` and run all cells. It runs on a CPU.

## Dataset

ECG5000 (Y. Chen and E. Keogh), UCR/UEA Time Series Classification Archive. H. A. Dau et al., "The UCR Time Series Archive", *IEEE/CAA Journal of Automatica Sinica*, 2019, [doi:10.1109/JAS.2019.1911747](https://doi.org/10.1109/JAS.2019.1911747).
