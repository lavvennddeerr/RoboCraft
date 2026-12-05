"""Look inside one PPG-DaLiA file. Prints facts only, changes nothing."""

import pickle
import sys

import numpy as np

# Only open the official dataset files: loading a pickle can run code.
with open(sys.argv[1], "rb") as file:
    data = pickle.load(file, encoding="latin1")

bvp = np.asarray(data["signal"]["wrist"]["BVP"], dtype=float)
acc = np.asarray(data["signal"]["wrist"]["ACC"], dtype=float)
labels = np.asarray(data["label"], dtype=float)
activity = np.asarray(data["activity"])

print("keys:", sorted(data))
print("BVP shape:", bvp.shape, "seconds:", len(bvp) / 64)
print("ACC shape:", acc.shape, "seconds:", len(acc) / 32)
print("ACC typical magnitude:", round(float(np.median(np.linalg.norm(acc, axis=1))), 3))
print("label windows:", len(labels), "first:", round(float(labels[0]), 3))
print("label min/max:", round(float(labels.min()), 1), round(float(labels.max()), 1))
print("activity shape:", activity.shape, "ids:", np.unique(activity).astype(int).tolist())
