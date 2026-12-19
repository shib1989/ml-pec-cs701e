from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

d = load_breast_cancer()
Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.3,
                                      random_state=0, stratify=d.target)
rf = RandomForestClassifier(n_estimators=300, max_features="sqrt",
                            oob_score=True, random_state=0).fit(Xtr, ytr)
print("test accuracy:", round(rf.score(Xte, yte), 3), " OOB:", round(rf.oob_score_, 3))
for i in rf.feature_importances_.argsort()[::-1][:3]:      # top 3 columns
    print(f"{d.feature_names[i]:20s} {rf.feature_importances_[i]:.3f}")
