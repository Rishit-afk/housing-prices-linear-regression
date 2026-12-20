import numpy as np
import pandas as pd
import json

test = pd.read_csv("housing_test.csv")

def scaling(to_scale, x_min, x_max):
    return (to_scale - x_min) / (x_max - x_min)

with open("train_to_evaluate.json", "r") as f:
    data = json.load(f)

x_min = data["x_min"]
x_max = data["x_max"]
y_min = data["y_min"]
y_max = data["y_max"]

w_pred = data["w_pred"]
b_pred = data["b_pred"]

avg_train_price = data["avg_train_price"]

rescaled_rmse_error = data["rescaled_rmse_error_train"]

x_test = test["SquareFeet"].to_numpy()
y_test = test["Price"].to_numpy()
x_scaled = scaling(x_test, x_min, x_max)

prediction = (w_pred*x_scaled) + b_pred
rescaled_prediction = prediction*(y_max - y_min) + y_min

baseline_error_test = (np.sum((y_test - avg_train_price)**2/len(y_test)))**(0.5)
print("baseline error on testing data -",baseline_error_test)

rmse_test_error = (np.sum((y_test - rescaled_prediction)**2/len(y_test)))**(0.5)


print("test RMSE -",rmse_test_error)

print("improvement over baseline -",(1 - (rmse_test_error/baseline_error_test))*100)

print("test RMSE vs train RMSE (% higher) -", ((rmse_test_error - rescaled_rmse_error)*100)/rescaled_rmse_error)



