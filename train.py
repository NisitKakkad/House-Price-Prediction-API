from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd
import joblib

print("Loading Datasets")
data = fetch_california_housing()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

print(f"Total Records: {X.shape[0]}")

# Splitting data
X_train, X_test, y_train, y_test = train_test_split(X, y ,test_size=0.2, random_state=42)

# Training the model
model = RandomForestRegressor(n_estimators=100, random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test,y_pred)
r2 = r2_score(y_test, y_pred)

# Evaluating the data

print(f"Average Error: {mae * 100000:,.0f}") # 49000/- inst. of 49122.123421
print(f"R2 Score: {r2}")

# Saving the model

joblib.dump(model, "house_model.joblib")
joblib.dump(list(X.columns), "house_features.joblib ")
 