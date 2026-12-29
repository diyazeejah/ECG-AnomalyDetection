"""Convert the ECG5000 text files from the UCR/UEA archive into ecg5000.npz.

Download ECG5000 from https://www.timeseriesclassification.com/description.php?Dataset=ECG5000,
put ECG5000_TRAIN.txt and ECG5000_TEST.txt next to this script, then run:

    python prepare_data.py
"""
import numpy as np


def load_split(path, expected_rows):
    table = np.loadtxt(path)
    if table.shape != (expected_rows, 141):  # one label column + 140 time points
        raise ValueError(f"{path}: expected ({expected_rows}, 141), found {table.shape}")
    return table[:, 1:].astype(np.float32), table[:, 0].astype(int)


if __name__ == "__main__":
    train_signals, train_labels = load_split("ECG5000_TRAIN.txt", 500)
    test_signals, test_labels = load_split("ECG5000_TEST.txt", 4500)
    np.savez_compressed("ecg5000.npz", train_signals=train_signals, train_labels=train_labels,
                        test_signals=test_signals, test_labels=test_labels)
    print("Saved ecg5000.npz")
