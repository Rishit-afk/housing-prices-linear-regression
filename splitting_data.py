import pandas as pd

dataframe = pd.read_csv("housing_price_dataset.csv")
print("rows - ",len(dataframe))

dataframe = dataframe[dataframe["Price"] >= 0]
print("rows -",len(dataframe))

splitat = int(0.8*len(dataframe))

train = dataframe.iloc[:splitat]
test = dataframe.iloc[splitat:]

train.to_csv("housing_train.csv", index=False)
test.to_csv("housing_test.csv", index=False)

