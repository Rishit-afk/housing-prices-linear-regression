import numpy as np
import pandas as pd
import json

def scaling(to_scale, x_min, x_max):
    return (to_scale - x_min) / (x_max - x_min)

    
train = pd.read_csv("housing_train.csv")

send = {}

x_train = train["SquareFeet"].to_numpy()
y_train = train["Price"].to_numpy()
x_min = train["SquareFeet"].min()
x_max = train["SquareFeet"].max()

y_min = train['Price'].min()
y_max = train["Price"].max()

x = np.array(scaling(x_train, x_min, x_max))
y = np.array(scaling(y_train, y_min, y_max))

def cost(x,y,w,b):
    m = len(x)
    calc_y = w*x + b
    return np.sum(((calc_y - y)**2)/(2*m))

def dj_dw(x,y,w,b):
    m = len(x)
    calc_y = w*x + b
    return np.sum(((calc_y - y)*x)/m)

def dj_db(x,y,w,b):
    m = len(x)
    calc_y = w*x + b
    return np.sum(((calc_y - y))/m)


e = 10**(-12)

def gradient_descent(x, y, w, b, e, alpha, iterations_limit):
    iterations = 0
    j = cost(x, y, w, b)
    cost_values = [j]
    reason = "iteration limit reached"
    while iterations < iterations_limit:
        old_w = w
        w -= alpha * dj_dw(x, y, w, b)
        b -= alpha * dj_db(x, y, old_w, b)
        new_cost = cost(x, y, w, b)
        iterations += 1
        if not np.isfinite(new_cost):
            reason = "diverged"
            break
        change = new_cost - j
        j = new_cost
        cost_values.append(j)
        if abs(change) <= e:
            reason = "change is small"
            break
    return w, b, cost_values, iterations, reason

result = gradient_descent(x,y,0,0,e,0.3,15000)
send["w_pred"] = result[0]
send["b_pred"] = result[1]
cost_val = result[2][-1]
rmse_train_error = (2*cost_val)**(0.5)
rescaled_rmse_error = rmse_train_error*(y_max - y_min)
send["rescaled_rmse_error_train"] = rescaled_rmse_error

parameters = {"x_min": float(x_min), "x_max": float(x_max), "y_min": float(y_min), "y_max": float(y_max)}

avg_train_price = np.sum(y_train) / len(y_train)

send["avg_train_price"] = avg_train_price

send.update(parameters)
with open("train_to_evaluate.json","w") as f:
    json.dump(send,f)


baseline_error = (np.sum((y_train - avg_train_price)**2) / len(y_train))**(0.5)

print("w -", result[0])
print("b -", result[1])
print("iterations -", result[3], f"({result[4]})")
print("train RMSE -", rescaled_rmse_error)
print("train baseline RMSE -", baseline_error)
print("improvement over baseline (train) -", (1 - rescaled_rmse_error / baseline_error) * 100)