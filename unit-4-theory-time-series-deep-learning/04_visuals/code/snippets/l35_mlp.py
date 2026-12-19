import numpy as np
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
for name, y in [("AND", [0, 0, 0, 1]), ("XOR", [0, 1, 1, 0])]:
    p = Perceptron(max_iter=100, random_state=0).fit(X, y)
    print(f"perceptron on {name}: {p.score(X, y) * 4:.0f} of 4 right")
mlp = MLPClassifier(hidden_layer_sizes=(4,), activation="tanh", solver="lbfgs",
                    random_state=1).fit(X, [0, 1, 1, 0])
print(f"MLP (4 hidden) on XOR: {mlp.score(X, [0, 1, 1, 0]) * 4:.0f} of 4 right")
