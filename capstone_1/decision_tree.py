import pandas as pd
import numpy as np

data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast', 'Sunny', 'Sunny', 'Rain'],
    'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Cool', 'Mild', 'Cool', 'Mild'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'Normal'],
    'Windy': [False, True, False, False, False, True, True, False, False, True],
    'PlayTennis': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes']
}

df = pd.DataFrame(data)

mapping = {

"Outlook" : {"Sunny": 2, "Overcast": 1, "Rain": 0},
"Temperature" : {"Hot": 2, "Mild": 1, "Cool": 0},
"Humidity" : {"High": 1, "Normal": 0},
"Windy" : {True: 1, False: 0},
"PlayTennis" : {"Yes": 1, "No": 0}
}

for element in mapping:
    df[element] = df[element].map(mapping[element])

def decision_tree(df):
    x = df.drop(columns=["PlayTennis"], axis=1)
    y = df["PlayTennis"]

    if len(df["PlayTennis"].unique()) == 1:
        return
    
    entropy_1 = -(y.value_counts()[0]/y.shape[0])*np.log2(y.value_counts()[0]/y.shape[0]) - (y.value_counts()[1]/y.shape[0])*np.log2(y.value_counts()[1]/y.shape[0])
    gain_list = {}
    for element in x.columns:
        gain = entropy_1
        for i in x[element].unique():
            subset = df[df[element] == i]
            entropy = -(subset["PlayTennis"].value_counts().get(0, 0)/len(subset))*np.log2(subset['PlayTennis'].value_counts().get(0,0)/len(subset)) - (subset['PlayTennis'].value_counts().get(1,0)/len(subset))*(np.log2(subset['PlayTennis'].value_counts().get(1,0)/len(subset)))
            gain = gain - entropy*(len(subset)/len(df))
        gain_list[element] = gain

    max_feature = max(gain_list, key=gain_list.get)

    for value in df[max_feature].unique() :
        subset = df[df[max_feature]==value]
        decision_tree(subset)

decision_tree(df)

