"""Load the repository's MATLAB model cells and column-oriented MNIST images."""
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def _directory(data_dir):
    return Path(data_dir) if data_dir else Path(__file__).resolve().parents[2] / "MNIST"


def load_model(model_name, data_dir=None):
    model = loadmat(_directory(data_dir) / (model_name + ".mat"))
    return ([np.asarray(w, dtype=float) for w in model["W"].ravel(order="F")],
            [np.asarray(b, dtype=float).ravel() for b in model["b"].ravel(order="F")])


def predict(W, b, image):
    x = np.reshape(image, (W[0].shape[1], -1), order="F")
    for w, bias in zip(W[:-1], b[:-1]):
        x = np.maximum(w @ x + np.reshape(bias, (-1, 1)), 0)
    out = W[-1] @ x + np.reshape(b[-1], (-1, 1))
    return out.argmax(axis=0), out


def load_dataset(W, b, data_dir=None):
    data = loadmat(_directory(data_dir) / "dataset.mat", variable_names=["test_images", "test_labels"])
    images = data["test_images"].astype(float) / 255
    labels = data["test_labels"].ravel().astype(int)
    keep = predict(W, b, images)[0] == labels
    return images[:, keep], labels[keep]
