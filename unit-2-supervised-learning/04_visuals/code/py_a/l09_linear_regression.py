from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

data = load_diabetes(scaled=False)            # 442 real patients
X = data.data[:, [2]]                         # one feature: BMI
y = data.target                               # disease progression after one year
model = LinearRegression().fit(X, y)          # finds theta_0 and theta_1
print("theta_1 (slope):    ", round(model.coef_[0], 2))
print("theta_0 (intercept):", round(model.intercept_, 2))
print("MSE on all 442:     ", round(mean_squared_error(y, model.predict(X)), 1))
print("prediction, BMI 30: ", round(model.predict([[30.0]])[0], 1))
