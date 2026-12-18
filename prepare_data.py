import numpy as np
import tensorflow_datasets as tfds

def to_np(ds):
    X, y = [], []
    for img, lab in tfds.as_numpy(ds):
        X.append(img[:, :, 0])
        y.append(int(lab) - 1)
    return np.array(X), np.array(y)

(tr, te), info = tfds.load(
    'emnist/letters',
    split=['train', 'test'],
    as_supervised=True,
    with_info=True
)
Xtr, ytr = to_np(tr)
Xte, yte = to_np(te)

np.savez_compressed('data/emnist_letters.npz',
                    Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
print("Saved:", Xtr.shape, Xte.shape)