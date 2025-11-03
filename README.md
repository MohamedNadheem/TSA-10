# Exp.no: 10   IMPLEMENTATION OF SARIMA MODEL
### Date: 03/11/2025
### Name : Mohamed Nadheem N
### Reg No : 212223240091 

### AIM:
To implement SARIMA model using python.
### ALGORITHM:
1. Explore the dataset
2. Check for stationarity of time series
3. Determine SARIMA models parameters p, q
4. Fit the SARIMA model
5. Make time series predictions and Auto-fit the SARIMA model
6. Evaluate model predictions
### PROGRAM:
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error

# ====== LOAD DATA ======
data = pd.read_csv("asiacup.csv")

# Make sure data is sorted by Year
data = data.sort_values(by='Year')

# Set 'Year' as index
data.set_index('Year', inplace=True)

# Change this to match your column name exactly
target_col = 'Avg Bat Strike Rate'  # <-- change if your CSV name differs

# ====== VISUALIZE DATA ======
plt.figure(figsize=(10, 6))
plt.plot(data.index, data[target_col], color='blue', marker='o')
plt.xlabel('Year')
plt.ylabel('Average Batting Strike Rate')
plt.title('Average Batting Strike Rate over Years (Asia Cup)')
plt.grid(True)
plt.show()

# ====== STATIONARITY TEST ======
def check_stationarity(timeseries):
    result = adfuller(timeseries.dropna())
    print('ADF Statistic:', result[0])
    print('p-value:', result[1])
    print('Critical Values:')
    for key, value in result[4].items():
        print(f'\t{key}: {value}')

check_stationarity(data[target_col])

# ====== ACF & PACF ======
plot_acf(data[target_col].dropna())
plt.show()

plot_pacf(data[target_col].dropna())
plt.show()

# ====== TRAIN-TEST SPLIT ======
train_size = int(len(data) * 0.8)
train, test = data[target_col][:train_size], data[target_col][train_size:]

# ====== FIT SARIMA MODEL ======
sarima_model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 2))  # season=2 since yearly data is short
sarima_result = sarima_model.fit(disp=False)

# ====== FORECAST ======
predictions = sarima_result.predict(start=len(train), end=len(train) + len(test) - 1, typ='levels')

# ====== EVALUATE ======
rmse = np.sqrt(mean_squared_error(test, predictions))
print('Root Mean Squared Error (RMSE):', rmse)

# ====== PLOT RESULTS ======
plt.figure(figsize=(10, 6))
plt.plot(train.index, train, label='Training Data', color='blue')
plt.plot(test.index, test, label='Actual Test Data', color='green')
plt.plot(test.index, predictions, label='Predicted Data', color='red', linestyle='--')
plt.xlabel('Year')
plt.ylabel('Average Batting Strike Rate')
plt.title('SARIMA Forecasting - Avg Batting Strike Rate')
plt.legend()
plt.grid(True)
plt.show()
```
### OUTPUT:
<img width="1027" height="730" alt="{D63937BA-8122-4336-A493-93D36308290E}" src="https://github.com/user-attachments/assets/5b9c37d1-a7eb-405a-9ed3-e61a8c39f8ab" />

<img width="678" height="491" alt="{4B63FE26-EBD7-45A3-A531-CE518D9CCFB7}" src="https://github.com/user-attachments/assets/eaae76e0-b283-49f8-a5d8-3529d45a8741" />

<img width="670" height="474" alt="{AEE7EA53-2DF3-4E29-A071-747933D4DF89}" src="https://github.com/user-attachments/assets/5f2dbbec-9d8f-4586-b98b-08e5d9043c1a" />

<img width="1018" height="604" alt="{18AF1ED7-1258-45D5-BC49-F448DF67C22C}" src="https://github.com/user-attachments/assets/7f6cc86a-5b30-4a84-8574-323f5f09c144" />

### RESULT:
Thus the program run successfully based on the SARIMA model.
