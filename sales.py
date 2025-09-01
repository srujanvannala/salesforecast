import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load your dataset (replace with your file path)
df = pd.read_excel("sales_forecast_20rows.xlsx")

# Features (independent variables) - using Product sales
X = df[["Product_A_Sales", "Product_B_Sales", "Product_C_Sales"]]

# Target (dependent variable) - Forecast for next month
y = df["Forecast_Next_Month"]

# Split data into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate performance
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Predict for new values (example)
new_data = pd.DataFrame({
    "Product_A_Sales": [400],
    "Product_B_Sales": [250],
    "Product_C_Sales": [180]
})
forecast = model.predict(new_data)
print("Predicted Next Month Sales:", int(forecast[0]))
