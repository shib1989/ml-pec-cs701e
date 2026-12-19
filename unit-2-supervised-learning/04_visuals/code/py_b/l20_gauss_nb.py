from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = load_wine(return_X_y=True)             # 178 wines, 13 measurements, 3 classes
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
nb = GaussianNB().fit(Xtr, ytr)               # one bell curve per feature per class
print("class priors :", nb.class_prior_.round(2))
print("alcohol means:", nb.theta_[:, 0].round(2))
print("test accuracy:", round(nb.score(Xte, yte), 3))
