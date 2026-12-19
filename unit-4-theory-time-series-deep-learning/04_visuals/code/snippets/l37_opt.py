import warnings; warnings.filterwarnings("ignore")
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X / 16, y, test_size=0.3, random_state=0)
for solver in ["sgd", "adam"]:                    # same step size, same 30 passes
    net = MLPClassifier(hidden_layer_sizes=(32,), solver=solver, momentum=0.0,
                        learning_rate_init=0.01, max_iter=30, random_state=0)
    net.fit(Xtr, ytr)
    print(f"{solver:4s}: loss after 30 passes = {net.loss_curve_[-1]:.3f}, "
          f"test accuracy = {net.score(Xte, yte):.3f}")
