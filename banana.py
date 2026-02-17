import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# --- User input ---
arrival = float(input("Enter Arrival Qty: "))
temp = float(input("Enter Temperature: "))
rain = float(input("Enter Rainfall: "))
month = int(input("Enter Month (1-12): "))

new_input = pd.DataFrame({
    'Arrival_Qty': [arrival],
    'Temperature': [temp],
    'Rainfall': [rain],
    'Month': [month]
})



# Load dataset
df = pd.read_csv("final_dataset.csv")  # Use the correct CSV

# Convert Date to datetime
# Convert Date to datetime safely
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')  # avoids parsing errors

# Drop invalid dates BEFORE splitting
invalid_dates = df['Date'].isna().sum()
if invalid_dates > 0:
    print(f"⚠️ Dropping {invalid_dates} rows due to invalid dates")
df = df.dropna(subset=['Date'])
df['Month'] = df['Date'].dt.month

# Check column names
print(df.columns)

# Features and target
X = df[['Arrival_Qty', 'Temperature', 'Rainfall', 'Month']]
y = df['Price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# -------- Linear Regression --------
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_mae = mean_absolute_error(y_test, lr_pred)

# -------- Random Forest --------
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_mae = mean_absolute_error(y_test, rf_pred)



lr_pred_new = lr.predict(new_input)
rf_pred_new = rf.predict(new_input)

print("Linear Regression predicts:", lr_pred_new[0])
print("Random Forest predicts:", rf_pred_new[0])


print("Linear Regression MAE:", lr_mae)
print("Random Forest MAE:", rf_mae)

# Plot comparison
plt.scatter(y_test, rf_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price (Random Forest)")
plt.title("Actual vs Predicted Banana Price")
plt.show()

print("Coefficients:", lr.coef_)
print("Intercept:", lr.intercept_)

# After predictions
df_test = X_test.copy()
df_test['Actual_Price'] = y_test
df_test['LR_Pred'] = lr_pred
df_test['RF_Pred'] = rf_pred

df_test.to_csv("predictions.csv", index=False)
print("✅ Predictions saved to predictions.csv")
