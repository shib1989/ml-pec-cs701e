import warnings; warnings.filterwarnings("ignore")
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, acf
co2 = sm.datasets.co2.load_pandas().data["co2"]          # weekly, Mauna Loa
m = co2.resample("MS").mean().interpolate()               # monthly, gaps filled
print("months:", len(m), m.index[0].date(), "to", m.index[-1].date())
print("first, last (ppm):", round(m.iloc[0], 1), round(m.iloc[-1], 1))
print("ACF at lag 1 and 12:", acf(m, nlags=12)[[1, 12]].round(3))
for name, s in [("raw", m), ("differenced", m.diff().dropna())]:
    print(f"ADF p-value, {name}: {adfuller(s)[1]:.4f}")
