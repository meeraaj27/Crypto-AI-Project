import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

# Load dataset (auto detect separator)
df = pd.read_csv("data.csv", sep=None, engine="python")

# Clean column names
df.columns = df.columns.str.strip()


print("Columns:", df.columns)   # DEBUG (important)

print("Dataset shape:", df.shape)

# Convert date
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

# Create feature
df['prev_close'] = df['close'].shift(1)

# Drop missing values
df = df.dropna()

# Features & target
X = df[['open', 'high', 'low', 'Volume USDT', 'prev_close']]
y = df['close']

# Train-test split (NO shuffle)
split = int(len(df) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Train model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Predict
pred = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, pred)
print("MAE:", mae)

# Graph
plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Actual")
plt.plot(pred, label="Predicted")
plt.legend()
plt.title("Crypto Prediction")
plt.show()

# Manual test prediction
new_data = [[50000, 51000, 49500, 1000000, 50500]]

prediction = model.predict(new_data)

print("Predicted Next Close Price:", prediction[0])

import pickle
pickle.dump(model, open("model.pkl", "wb"))
print("Model saved successfully")