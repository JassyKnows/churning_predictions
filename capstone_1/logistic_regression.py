import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

df_x = pd.read_csv("./churn_dataset/customer_churn_dataset-training-master.csv")
df_y = pd.read_csv("./churn_dataset/customer_churn_dataset-testing-master.csv")
df = pd.concat([df_x, df_y]).reset_index(drop=True)

y = df.loc[:9, "Churn"]
y = np.array(y)
df = df.drop(["Churn"], axis=1)
print(y)

df = df[:10]

def label_encoding(column):
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])

for column in df.columns:
    if (df[column].nunique() < 10 ):
        label_encoding(column)

weights = np.random.rand(df.shape[1])
bias = np.random.rand()

def z_function(df):
    z_table = []
    for index, element in df.iterrows():
        x = element.values.astype(float)
        z = bias + np.dot(weights, x)
        z_table = np.append(z_table, z)
        z_table = np.array(z_table)

    return z_table
    
def sigmoid(z):
    sigmoid = 1/(1+np.exp(-z))
    return sigmoid

def probability(sigmoid):
    return (sigmoid > 0.5).astype(int)

def loss_derivatives(element, pred, y):
    deriv_loss_w = np.dot(element.T, (pred - y).reshape(-1,1)) / element.shape[0]
    deriv_loss_b = np.sum(pred - y) / element.shape[0]
    return deriv_loss_w, deriv_loss_b

def new_values(dlw, dlb, weights, bias):
    a=0.1
    weights = weights - np.dot(a, dlw)
    bias = bias - np.dot(a, dlb)
    return weights, bias

epochs = 1000
for i in range(epochs):
    z_values= z_function(df)
    sigm = sigmoid(z_values)
    preds = probability(sigm)
    dlw, dlb = loss_derivatives(df, sigm, y)
    weights, bias = new_values(dlw, dlb, weights, bias)

