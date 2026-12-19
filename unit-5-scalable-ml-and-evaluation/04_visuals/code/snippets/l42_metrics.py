from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.metrics import precision_score as prec, recall_score as rec
d = load_breast_cancer(); X = d.data[:, [1, 5]]; y = 1 - d.target  # 1 = malignant
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y,
                                          random_state=0)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_tr, y_tr)
score = model.predict_proba(X_te)[:, 1]; pred = (score >= 0.5).astype(int)
print(confusion_matrix(y_te, pred, labels=[1, 0]))
print(f"precision {prec(y_te, pred):.3f}  recall {rec(y_te, pred):.3f}")
print(f"F1 {f1_score(y_te, pred):.3f}  ROC-AUC {roc_auc_score(y_te, score):.3f}")
