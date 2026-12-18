import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score
from src.features import extract_hog

d = np.load('data/emnist_letters.npz')
Xte, yte = d['Xte'], d['yte']
Fte = extract_hog(Xte, 4)

model = joblib.load('results/model_hog.pkl')
pred = model.predict(Fte)

acc = (pred == yte).mean()
f1 = f1_score(yte, pred, average='macro')
print(f"ACC={acc:.4f}  F1={f1:.4f}")

cm = confusion_matrix(yte, pred)
plt.figure(figsize=(10, 10))
plt.imshow(cm, cmap='Blues')
plt.colorbar()
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion matrix — EMNIST Letters')
plt.savefig('results/confusion_matrix.png', dpi=150, bbox_inches='tight')

pairs = []
for i in range(26):
    for j in range(26):
        if i != j and cm[i, j] > 0:
            pairs.append((cm[i, j], chr(65 + i), chr(65 + j)))
pairs.sort(reverse=True)
print("Top confused pairs:", pairs[:3])