import warnings; warnings.filterwarnings("ignore")
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix
X, y = load_digits(return_X_y=True)                       # 1,797 digits, 8 x 8
Xtr, Xte, ytr, yte = train_test_split(X / 16, y, test_size=0.3, random_state=0)
net = MLPClassifier(hidden_layer_sizes=(64,), activation="relu", solver="adam",
                    max_iter=300, random_state=0).fit(Xtr, ytr)
print("weights:", sum(w.size for w in net.coefs_ + net.intercepts_))
print("train accuracy:", round(net.score(Xtr, ytr), 3))
print("test accuracy: ", round(net.score(Xte, yte), 3))
cm = confusion_matrix(yte, net.predict(Xte))
print("wrong answers out of", len(yte), ":", len(yte) - cm.trace())
