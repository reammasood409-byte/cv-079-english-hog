import numpy as np
import joblib
import time
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from src.features import extract_hog

d = np.load('data/emnist_letters.npz')
Xtr, ytr, Xte, yte = d['Xtr'], d['ytr'], d['Xte'], d['yte']

# Baseline
t0 = time.time()
from sklearn.linear_model import SGDClassifier
base = SGDClassifier(max_iter=10, random_state=0).fit(
    Xtr.reshape(len(Xtr), -1), ytr)
base_acc = (base.predict(Xte.reshape(len(Xte), -1)) == yte).mean()
print("Baseline raw-pixel acc:", round(base_acc, 4),
      "time:", round(time.time() - t0, 1))

# HOG 4x4
t0 = time.time()
Ftr = extract_hog(Xtr, 4)
Fte = extract_hog(Xte, 4)
print("HOG 4x4 dim:", Ftr.shape[1])

# تقليل عينات التدريب لتسريع التنفيذ
idx = np.random.RandomState(0).choice(len(Ftr), 30000, replace=False)
Ftr_s, ytr_s = Ftr[idx], ytr[idx]

pipe = make_pipeline(
    PCA(n_components=0.95, svd_solver='full'),
    SVC(C=10, gamma='scale', kernel='rbf')
)
pipe.fit(Ftr_s, ytr_s)
hog_acc = (pipe.predict(Fte) == yte).mean()
print("HOG+PCA+SVM acc:", round(hog_acc, 4),
      "time:", round(time.time() - t0, 1))

joblib.dump(pipe, 'results/model_hog.pkl')