# ==========================================================
# PRODUCT DEMAND FORECASTING - ADVANCED PROGRAM
# ==========================================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error
from math import sqrt

# For ARIMA Model
from statsmodels.tsa.arima.model import ARIMA

# ----------------------------------------------------------
# STEP 1: LOAD DATASET
# ----------------------------------------------------------
# CSV format: Date, Sales
data = pd.read_csv("sales_data.csv")

print("\n--- RAW DATA ---")
print(data.head())

# ----------------------------------------------------------
# STEP 2: DATA PREPROCESSING
# ----------------------------------------------------------
# Convert Date column
data['Date'] = pd.to_datetime(data['Date'])

# Set Date as index
data.set_index('Date', inplace=True)

# Sort data
data = data.sort_index()

# Handle missing values
data['Sales'].fillna(method='ffill', inplace=True)

print("\n--- CLEANED DATA ---")
print(data.head())

# ----------------------------------------------------------
# STEP 3: DATA VISUALIZATION
# ----------------------------------------------------------
plt.figure(figsize=(12,6))
plt.plot(data['Sales'], label='Original Sales')
plt.title("Sales Data Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid()
plt.show()

# ----------------------------------------------------------
# STEP 4: MOVING AVERAGE
# ----------------------------------------------------------
data['MA_3'] = data['Sales'].rolling(window=3).mean()
data['MA_7'] = data['Sales'].rolling(window=7).mean()

plt.figure(figsize=(12,6))
plt.plot(data['Sales'], label='Original')
plt.plot(data['MA_3'], label='3-Day Moving Avg')
plt.plot(data['MA_7'], label='7-Day Moving Avg')
plt.title("Moving Average Analysis")
plt.legend()
plt.grid()
plt.show()

# ----------------------------------------------------------
# STEP 5: TREND ANALYSIS (LINEAR REGRESSION)
# ----------------------------------------------------------
# Create numeric index
data['Time'] = np.arange(len(data))

# Fit line: y = mx + c
coefficients = np.polyfit(data['Time'], data['Sales'], 1)
trend = np.poly1d(coefficients)

data['Trend'] = trend(data['Time'])

plt.figure(figsize=(12,6))
plt.plot(data['Sales'], label='Actual Sales')
plt.plot(data['Trend'], label='Trend Line', linestyle='--')
plt.title("Trend Analysis")
plt.legend()
plt.grid()
plt.show()

# ----------------------------------------------------------
# STEP 6: SPLIT DATA (TRAIN & TEST)
# ----------------------------------------------------------
train_size = int(len(data) * 0.8)
train, test = data['Sales'][0:train_size], data['Sales'][train_size:]

print("\nTrain Size:", len(train))
print("Test Size:", len(test))

# ----------------------------------------------------------
# STEP 7: ARIMA MODEL
# ----------------------------------------------------------
# Fit ARIMA model
model = ARIMA(train, order=(2,1,2))
model_fit = model.fit()

print("\n--- ARIMA MODEL SUMMARY ---")
print(model_fit.summary())

# ----------------------------------------------------------
# STEP 8: PREDICTION
# ----------------------------------------------------------
predictions = model_fit.forecast(steps=len(test))

# ----------------------------------------------------------
# STEP 9: EVALUATION
# ----------------------------------------------------------
rmse = sqrt(mean_squared_error(test, predictions))
print("\nRMSE:", rmse)

# ----------------------------------------------------------
# STEP 10: PLOT PREDICTIONS
# ----------------------------------------------------------
plt.figure(figsize=(12,6))
plt.plot(train.index, train, label='Training Data')
plt.plot(test.index, test, label='Actual Data')
plt.plot(test.index, predictions, label='Predicted Data')
plt.title("ARIMA Forecast vs Actual")
plt.legend()
plt.grid()
plt.show()

# ----------------------------------------------------------
# STEP 11: FUTURE FORECAST
# ----------------------------------------------------------
future_steps = 10
future_forecast = model_fit.forecast(steps=future_steps)

# Create future dates
future_dates = pd.date_range(start=data.index[-1], periods=future_steps+1, freq='D')[1:]

# Display forecast
print("\n--- FUTURE DEMAND FORECAST ---")
for date, value in zip(future_dates, future_forecast):
    print(f"{date.date()} : {value:.2f}")

# ----------------------------------------------------------
# STEP 12: PLOT FUTURE FORECAST
# ----------------------------------------------------------
plt.figure(figsize=(12,6))
plt.plot(data.index, data['Sales'], label='Historical Data')
plt.plot(future_dates, future_forecast, label='Future Forecast', linestyle='--')
plt.title("Future Demand Forecast")
plt.legend()
plt.grid()
plt.show()

# ----------------------------------------------------------
# STEP 13: SAVE RESULTS
# ----------------------------------------------------------
forecast_df = pd.DataFrame({
    'Date': future_dates,
    'Forecasted_Sales': future_forecast
})

forecast_df.to_csv("forecast_output.csv", index=False)

print("\nForecast saved to 'forecast_output.csv'")