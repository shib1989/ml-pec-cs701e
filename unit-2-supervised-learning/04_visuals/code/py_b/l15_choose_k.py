from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)                  # 150 flowers, 4 measurements
Xtr, Xho, ytr, yho = train_test_split(X, y, test_size=0.3,
                                      random_state=0, stratify=y)
for k in [1, 5, 15, 51, 101]:                       # try a few k values
    knn = KNeighborsClassifier(n_neighbors=k)       # Euclidean by default
    knn.fit(Xtr, ytr)
    print("k =", k, " held-out accuracy =", round(knn.score(Xho, yho), 3))
