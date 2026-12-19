import numpy as np
from sklearn.linear_model import LinearRegression

bmi = np.array([20.2, 23.0, 25.7, 29.0, 32.0, 35.1])   # six real patients
y = np.array([79, 135, 155, 170, 215, 263])
x = bmi - bmi.mean()                  # BMI measured from 27.5
t0, t1, alpha = 0.0, 0.0, 0.02        # start flat; alpha = step size
for step in range(200):
    e = (t0 + t1 * x) - y             # errors of the current line
    t0 = t0 - alpha * 2 * e.mean()
    t1 = t1 - alpha * 2 * (e * x).mean()
print("gradient descent:", round(t0, 2), round(t1, 3))
lr = LinearRegression().fit(x.reshape(-1, 1), y)
print("sklearn (exact): ", round(lr.intercept_, 2), round(lr.coef_[0], 3))
