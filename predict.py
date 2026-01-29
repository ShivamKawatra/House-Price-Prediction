import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

data = pd.read_csv(r"D:\Shivam\Projects\house-price-prediction\data.csv")
print(data.head(5))
print(data.info())

x = data.drop(["date","view","waterfront","price","sqft_lot","condition","sqft_above","street","country","city","statezip","sqft_basement"],axis='columns')

y = data["price"]
y = y.astype(int)

print(y.info())
print(x.info())

x = x.apply(np.int64)
print(x.info())

print(x)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(x_train, y_train)
print(lr.score(x_train, y_train))
print(lr.predict([[3 ,         1   ,      1340 ,      1  ,    1955  ,        2005]]))

y_prediction = lr.predict(x_test)
y_prediction=y_prediction.reshape(1,-1)
y_prediction=y_prediction.astype(int)

predict = pd.DataFrame(y_prediction.reshape(1,-1))
print(predict.head(10))

scores = []
for i in range(1000):
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=i)
    lr2 = LinearRegression()
    lr2.fit(x_train, y_train)
    y_pred=lr2.predict(x_test)
    scores.append(r2_score(y_test, y_pred))

print(scores[np.argmax(scores)])
print(lr2.predict([[3 ,         1   ,      1340 ,      1  ,    1955  ,        2005]]))
