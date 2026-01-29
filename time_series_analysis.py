# Time Series Analysis Using ARIMA
# Author: Eddycollins Muthomi
# Description: Time series analysis and forecasting using Kaggle temperature dataset

import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

# Load dataset
data = pd.read_csv("daily-min-temperatures.csv")

# Convert Date column to datetime
data['Date'] = pd.to_datetime(data['Date'])
data.set_index('Date', inplace=True)

# Plot the time series
plt.figure()
plt.plot(data['Temp'])
plt.title("Daily Minimum Temperatures in Melbourne")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.show()

# Fit ARIMA model
model = ARIMA(data['Temp'], order=(5, 1, 0))
model_fit = model.fit()

# Print model summary
print(model_fit.summary())

# Forecast next 10 days
forecast = model_fit.forecast(steps=10)
print("Forecast for the next 10 days:")
print(forecast)
