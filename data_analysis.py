import pandas as pd
import dask.dataframe as dd
import time
#2.1 Data Acquisition

big_dataset = pd.read_csv('C:/Users/kkyuj/Downloads/Trips_by_Distance (1).csv')
small_dataset = pd.read_csv('C:/Users/kkyuj/Downloads/Trips_Full Data (1).csv')
big_dataset['Date'] = pd.to_datetime(big_dataset['Date'])
small_dataset['Date'] = pd.to_datetime(small_dataset['Date'])

#2.2 Data Pre-processing

iv = big_dataset[['Population Staying at Home', 'Population Not Staying at Home', 'Week', 'Month']]
dv = big_dataset['Number of Trips']
iv = iv.fillna(iv.mean(numeric_only=True))

onlyNational = big_dataset[big_dataset['Level'] == "National"]
onlyNational = onlyNational.drop(columns=['State FIPS', 'State Postal Code', 'County FIPS', 'County Name'])

#2.3 Data cleaning

missing_values = onlyNational.isnull().sum()
duplicate_rows = onlyNational.duplicated().sum()
onlyNational = onlyNational.drop_duplicates()

#2.4 Data classification

trip_columns = ['Number of Trips <1', 'Number of Trips 1-3','Number of Trips 3-5', 'Number of Trips 5-10', 'Number of Trips 10-25', 'Number of Trips 25-50', 'Number of Trips 50-100', 'Number of Trips 100-250', 'Number of Trips 250-500','Number of Trips >=500']

tripCategorize = onlyNational[trip_columns]
print(tripCategorize.head())

#2.5 parallel computing

# Serial processing
sStart = time.time()
sResult = tripCategorize.mean(numeric_only=True)
sEnd = time.time()
sTime = sEnd - sStart

print("Serial processing result is:")
print(sResult)
print("Serial processing time is:", sTime, "seconds")

# Parallel processing

partitions = [2, 4, 8, 10, 20]
parallelTimes = {}

for p in partitions:
    pStart = time.time()

    dbDataset = dd.from_pandas(big_dataset, npartitions=p)
    dNational = dbDataset[dbDataset['Level'] == "National"]
    dNational = dNational.drop(columns=['State FIPS', 'State Postal Code', 'County FIPS', 'County Name'])
    dTripCategorize = dNational[trip_columns]

    dResult = dTripCategorize.mean().compute()

    pEnd = time.time()
    pTime = pEnd - pStart
    parallelTimes[p] = pTime

    print("Number of partitions:", p)
    print(dResult)
    print("Parallel processing time:", pTime, "seconds")

print("Execution times for different partitions:")
print(parallelTimes)

#2.6 Data processing

print("Serial processed data:")
print(tripCategorize.head())
print("Serial mean values:")
print(sResult)

print("Parallel processed data:")
print(dTripCategorize.head())
print("Parallel mean values:")
print(dResult)

#2.7 Data modelling

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


x = onlyNational[['Number of Trips 1-3']]
y = onlyNational[['Number of Trips 5-10']]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(x_train, y_train)

#2.8 Model evaluation

trainScore = model.score(x_train, y_train)
testScore = model.score(x_test, y_test)

print("Train R²:", trainScore)
print("Test R²:", testScore)
print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_)

y_pred = model.predict(x_test)
print("Predicted response:")
print(y_pred)

from sklearn.metrics import mean_squared_error
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)

#2.9 Data analysis

national_only = big_dataset[big_dataset['Level'] == "National"]
national_only = national_only[['Number of Trips 10-25', 'Number of Trips 50-100', 'Date']]

set1 = national_only[national_only['Number of Trips 10-25'] > 10000000]
set2 = national_only[national_only['Number of Trips 50-100'] > 10000000]
set3 = national_only[(national_only['Number of Trips 10-25'] > 10000000) & (national_only['Number of Trips 50-100'] > 10000000)]
set4 = national_only[(national_only['Number of Trips 10-25'] > 10000000) & (national_only['Number of Trips 50-100'] < 10000000)]

print("Number of rows in Set 1:", len(set1))
print("Number of rows in Set 2:", len(set2))
print("Number of rows in Set 3:", len(set3))
print("Number of rows in Set 4:", len(set4))

#2.10 Data visualization

import matplotlib.pyplot as plt

x_test_values = x_test.values.flatten()
y_test_values = y_test.values.flatten()
y_pred_values = y_pred.flatten()

sIndex = x_test_values.argsort()
x_test_sorted = x_test_values[sIndex]
y_pred_sorted = y_pred_values[sIndex]


plt.scatter(x_test_values, y_test_values)
plt.plot(x_test_sorted, y_pred_sorted)
plt.xlabel('Number of Trips 1-3')
plt.ylabel('Number of Trips 5-10')
plt.title('Linear Regression')
plt.show()

plt.scatter(set1['Date'], set1['Number of Trips 10-25'])
plt.xlabel('Date')
plt.ylabel('Number of Trips 10-25')
plt.title('Set 1: Number of Trips 10-25 > 10,000,000')
plt.show()

plt.scatter(set2['Date'], set2['Number of Trips 50-100'])
plt.xlabel('Date')
plt.ylabel('Number of Trips 50-100')
plt.title('Set 2: Number of Trips 50-100 > 10,000,000')
plt.show()

plt.scatter(set3['Date'], set3['Number of Trips 50-100'])
plt.xlabel('Date')
plt.ylabel('Number of Trips 50-100')
plt.title('Set 3: Both True')
plt.show()

plt.scatter(set4['Date'], set4['Number of Trips 50-100'])
plt.xlabel('Date')
plt.ylabel('Number of Trips 50-100')
plt.title('Set 4: Only one condition is met')
plt.show()

#3.1

serial_times = []

for _ in range(5):
    sStart = time.time()
    sResult = tripCategorize.mean(numeric_only=True)
    sEnd = time.time()
    serial_times.append(sEnd - sStart)

averageSerial = sum(serial_times) / len(serial_times)

partitions = [2, 4, 8, 10, 20]
averageParallel = {}

for p in partitions:
    run_times = []

    for _ in range(5):
        pStart = time.time()

        dbDataset = dd.from_pandas(big_dataset, npartitions=p)
        dNational = dbDataset[dbDataset['Level'] == "National"]
        dNational = dNational.drop(columns=['State FIPS', 'State Postal Code', 'County FIPS', 'County Name'])
        dTripCategorize = dNational[trip_columns]

        dResult = dTripCategorize.mean().compute()

        pEnd = time.time()
        run_times.append(pEnd - pStart)

    averageParallel[p] = sum(run_times) / len(run_times)

# Print average times
print("Average serial execution time:", averageSerial, "seconds")
print("Average parallel computing times:")
for p in averageParallel:
    print("Partitions:", p, "Average time:", averageParallel[p], "seconds")

# Create bar chart using average times
labels = ['Serial', '2', '4', '8', '10', '20']
times = [averageSerial,averageParallel[2], averageParallel[4], averageParallel[8], averageParallel[10],averageParallel[20]]

plt.figure(figsize=(8, 5))
plt.bar(labels, times)
plt.xlabel('Processing Method / Number of Partitions')
plt.ylabel('Average Execution Time (seconds)')
plt.title('Average Execution Time for Serial and Parallel Processing')
plt.show()