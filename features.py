import numpy as np
from skimage.feature import hog

def extract_hog(X, cell=4):
    feats = []
    for img in X:
        img = img.astype(np.float32) / 255.0
        feats.append(hog(img,
                         orientations=9,
                         pixels_per_cell=(cell, cell),
                         cells_per_block=(2, 2)))
    return np.array(feats)