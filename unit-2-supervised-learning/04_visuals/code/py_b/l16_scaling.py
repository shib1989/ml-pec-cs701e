from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

X, y = load_wine(return_X_y=True)                  # 178 wines, 13 measurements
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
knn = KNeighborsClassifier(n_neighbors=5)
print("raw     :", round(knn.fit(Xtr, ytr).score(Xte, yte), 3))
sc = StandardScaler().fit(Xtr)                     # learn mean and sd on TRAIN only
knn_w = KNeighborsClassifier(n_neighbors=5, weights="distance")
for name, model in [("scaled  :", knn), ("weighted:", knn_w)]:
    model.fit(sc.transform(Xtr), ytr)
    print(name, round(model.score(sc.transform(Xte), yte), 3))
