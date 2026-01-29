import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

dataset = pd.read_csv(r"D:\Shivam\Projects\house-price-prediction\data.csv")
print(dataset.head(5))
print("Null Values: ", dataset.isnull().sum())
print("Duplicate Values: ", dataset.duplicated().sum())
print(dataset.info())
plt.boxplot([dataset["bedrooms"], dataset["bathrooms"],dataset["sqft_living"],dataset["sqft_lot"],dataset["floors"],dataset["waterfront"], dataset["view"], dataset["condition"],dataset["yr_built"],dataset["yr_renovated"],dataset["price"]], labels=["bedrooms", "bathrooms","sqft_living","sqft_lot","floors","waterfront", "view", "condition","yr_built","yr_renovated","price"])
#plt.show()

#outliers removal
dataset["sqft_lot2"]=np.log1p(dataset["sqft_lot"])
dataset["sqft"]=np.log1p(dataset["sqft_living"])
dataset["price2"]=np.log1p(dataset["price"])
plt.boxplot([dataset["bedrooms"], dataset["bathrooms"],dataset["sqft"],dataset["sqft_lot2"],dataset["floors"],dataset["waterfront"], dataset["view"], dataset["condition"],dataset["yr_built"],dataset["yr_renovated"], dataset["price2"]], labels=["bedrooms", "bathrooms","sqft_living","sqft_lot","floors","waterfront", "view", "condition","yr_built","yr_renovated","price"])
#plt.show()
dataset[['price','price2']].boxplot()
#plt.show()
dataset[['sqft_lot','sqft_lot2']].boxplot()
#plt.show()
dataset[['sqft_living','sqft']].boxplot()
#plt.show()
print(dataset["sqft"])
print(dataset["sqft_lot2"])
print(dataset["price2"])

#training data
x = dataset[["bedrooms", "bathrooms","sqft","sqft_lot2","floors","waterfront", "view", "condition","yr_built","yr_renovated"]]
y = dataset["price2"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

sc=StandardScaler()
x_train_scaled = sc.fit_transform(x_train)
x_test_scaled = sc.fit_transform(x_test)

model = Ridge(alpha=1.0)
model.fit(x_train_scaled, y_train)
print(model.score(x_test_scaled, y_test))
print(model.score(x_train_scaled, y_train))

lr = LinearRegression()
lr.fit(x_train_scaled, y_train)
print(lr.score(x_test_scaled, y_test))
print(lr.score(x_train_scaled, y_train))
#print(lr.predict([[3.0,1.5,1340,1.5,0,0,3,1955,2005]]))