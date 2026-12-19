import pandas as pd, statsmodels.api as sm
from sklearn.linear_model import LinearRegression
co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
df = pd.DataFrame({f"lag{k}": co2.shift(k) for k in (1, 2, 12)})
df["target"] = co2                             # this month, from past months
df = df.dropna()
train, test = df[:-24], df[-24:]               # last 2 years kept for testing
lr = LinearRegression().fit(train.drop(columns="target"), train.target)
err = (lr.predict(test.drop(columns="target")) - test.target).abs().mean()
print("table rows:", len(df), " columns:", list(df.columns))
print("lag-model mean error (ppm):", round(err, 3))
