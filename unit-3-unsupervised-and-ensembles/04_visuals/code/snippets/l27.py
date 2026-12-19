from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
tree = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100,
                        oob_score=True, random_state=0).fit(Xtr, ytr)
print("one tree,  test accuracy:", round(tree.score(Xte, yte), 3))
print("100 trees, test accuracy:", round(bag.score(Xte, yte), 3))
print("100 trees, OOB accuracy: ", round(bag.oob_score_, 3))
