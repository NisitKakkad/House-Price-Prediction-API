import pandas as pd
from sklearn.datasets import fetch_california_housing

data = fetch_california_housing()

df = pd.DataFrame(data.data, columns=data.feature_names)

df["Price"] = data.target

print("Shape", df.shape)
print(df.head())
print(df.describe())
