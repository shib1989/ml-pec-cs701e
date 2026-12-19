import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split as split
from sklearn.neural_network import MLPRegressor
X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = split(X / 16, y, test_size=0.3, random_state=0)
ae = MLPRegressor(hidden_layer_sizes=(32, 2, 32), activation="tanh",
                  max_iter=800, learning_rate_init=0.003, tol=1e-7,
                  n_iter_no_change=50, random_state=0)
ae.fit(Xtr, Xtr)                          # target = input: copy it
h = np.tanh(Xte @ ae.coefs_[0] + ae.intercepts_[0])     # encoder
code = np.tanh(h @ ae.coefs_[1] + ae.intercepts_[1])    # 2 numbers
print("first test digit ->", code[0].round(2))
print("rebuild error:", round(((ae.predict(Xte) - Xte) ** 2).mean(), 4))
