import warnings; warnings.filterwarnings("ignore")
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
train, test = co2[:-24], co2[-24:]               # forecast the last 2 years
for seas in [(0, 0, 0, 0), (0, 1, 1, 12)]:        # without / with a yearly part
    fit = ARIMA(train, order=(1, 1, 1), seasonal_order=seas).fit()
    err = (fit.forecast(24) - test).abs().mean()
    print("ARIMA(1,1,1), yearly part", seas, "-> mean error", round(err, 3), "ppm")
