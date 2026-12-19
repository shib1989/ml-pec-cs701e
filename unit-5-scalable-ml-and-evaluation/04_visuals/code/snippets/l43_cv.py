from sklearn.datasets import load_iris
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)     # stored sorted: 50, 50, 50 by class
knn = KNeighborsClassifier(n_neighbors=5)
plain = cross_val_score(knn, X, y, cv=KFold(3))
skf = StratifiedKFold(5, shuffle=True, random_state=0)
strat = cross_val_score(knn, X, y, cv=skf)
print("plain 3-fold :", plain.round(3))
print("stratified 5 :", strat.round(3))
print(f"report: {strat.mean():.3f} ± {strat.std():.3f}")
