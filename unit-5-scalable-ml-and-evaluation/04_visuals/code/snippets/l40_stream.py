import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDClassifier

X, y = load_digits(return_X_y=True); X = X / 16       # 1,797 real digit images
X_s, X_t, y_s, y_t = train_test_split(X, y, test_size=0.3, stratify=y,
                                      random_state=0)
model = SGDClassifier(loss="log_loss", average=True, random_state=0)
for k in range(0, len(X_s), 50):                       # the stream: 50 at a time
    model.partial_fit(X_s[k:k+50], y_s[k:k+50], classes=np.arange(10))
    if k // 50 in (0, 5, 25):
        print(f"after batch {k//50 + 1:2d}: accuracy {model.score(X_t, y_t):.3f}")
