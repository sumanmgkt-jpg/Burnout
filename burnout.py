import pandas as pd
import numpy as np

# Read dataset
data = pd.read_csv("employee_burnout_dataset_1000_records.csv")

print("Dataset Loaded Successfully")
print(data.head())

# Remove employee_id column
data.drop(columns=["employee_id"], inplace=True)

# Separate features and target
X = data.iloc[:, :-1].to_numpy()
y = data.iloc[:, -1].to_numpy()

# 80% Training, 20% Testing
train_size = int(len(data) * 0.8)

X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Add bias term
X_train = np.hstack((np.ones((X_train.shape[0], 1)), X_train))
X_test = np.hstack((np.ones((X_test.shape[0], 1)), X_test))

# Normal Equation
theta = np.linalg.solve(X_train.T @ X_train,
                        X_train.T @ y_train)

# Predict values
predictions = X_test.dot(theta)

# Evaluation Metrics
errors = y_test - predictions

mae = np.mean(np.abs(errors))
mse = np.mean(errors ** 2)
rmse = np.sqrt(mse)

ss_res = np.sum(errors ** 2)
ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
r2 = 1 - (ss_res / ss_tot)

print("\nResults")
print("MAE =", round(mae, 4))
print("MSE =", round(mse, 4))
print("RMSE =", round(rmse, 4))
print("R2 Score =", round(r2, 4))

# Display coefficients
features = ["Intercept"] + list(data.columns[:-1])

print("\nFeature Coefficients")
for feature, value in zip(features, theta):
    print(f"{feature}: {value:.4f}")