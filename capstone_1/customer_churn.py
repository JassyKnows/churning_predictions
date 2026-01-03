import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import classification_report, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import seaborn as sns

#loading the dataset

df_x = pd.read_csv("./churn_dataset/customer_churn_dataset-training-master.csv")
df_y = pd.read_csv("./churn_dataset/customer_churn_dataset-testing-master.csv")
df = pd.concat([df_x, df_y]).reset_index(drop=True) #removes dataframes index duplicates values

df_x.head()
df_y.head()
df.head()

df.describe()
# df.min()
# df.max()

df.nunique()
df["CustomerID"].value_counts()
df.shape
df = df.dropna()

df = df.drop(["CustomerID"], axis=1)

for column in df.columns:
    if df[column].dtype == "float64":
        df_int = (df[column] % 1 == 0)
        # print(f"column: {column}: {df_int.sum()}")
        if df_int.all():
            df[column] = df[column].astype("int64")

# print(df.info())

for column in df.columns:
    if df[column].dtype == "object":
        df_val_count = df[column].value_counts()
        df_count = df[column].nunique()
        # print(f"{column}:{df_count}")
        # print(df_val_count)

def label_encoding(column):
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])

for column in df.columns:
    if (df[column].nunique() < 10 and column != "Contract Length"):
        label_encoding(column)

map_contractlen = {"Monthly": 0, "Quarterly":1, "Annual":2}
df["Contract Length"] = df["Contract Length"].map(map_contractlen)

df.info()

menu = st.sidebar.radio("Go to", ["Outliers Handling", "Visualisation", "LDA", "Training Results"])
df_original = df.copy() #store it to visualise on streamlit otherwise itll visualise lda values

def outliers_handling(df_original):
    st.title("Outliers handling")
    if "df_original" not in st.session_state:
        st.session_state.df_original = df_original.copy()
    df_original = st.session_state.df_original
    attribute = st.selectbox("Select numeric attributes: ", [column for column in df_original.columns if (df_original[column].nunique() > 10)])
    fig, ax = plt.subplots()
    sns.boxplot(x=df_original[attribute], ax=ax, fliersize=3, linewidth=1.2, color="lightcoral")
    st.pyplot(fig)

def visualition():
    df_original = st.session_state.df_original
    subtype_options = ["All", "Monthly", "Quarterly", "Annual"]
    subtype = st.selectbox("Select the type of subscription: ", subtype_options)
    if subtype == "All":
        chosen_subtype = df_original
    else:
        chosen_subtype = df_original[df_original["Contract Length"] == map_contractlen[subtype]]
    col1, col2 = st.columns(2)
    age_bins = [18, 25, 35, 45, 55, 65]
    tenure_bins = [1, 15, 30, 45, 60]
    chosen_subtype["Age Bins"] = pd.cut(chosen_subtype["Age"], bins=age_bins, labels=["18-25", "25-35", "35-45", "45-55", "55-65"])
    chosen_subtype["Tenure Bins"] = pd.cut(chosen_subtype["Tenure"], bins=tenure_bins, labels=["1-15", "15-30", "30-45", "45-60"])
    with col1:
         fig1, ax1 = plt.subplots(figsize=(6,4))
         sns.countplot(
              x="Tenure Bins",
              hue="Churn",
              data=chosen_subtype,
              palette="Pastel1",
              ax=ax1
)
         st.pyplot(fig1)
    with col2:
         fig2, ax2 = plt.subplots(figsize=(6,4))
         sns.countplot(
              x="Age Bins",
              hue="Churn",
              data=chosen_subtype,
              palette="Pastel1",
              ax=ax2
)
         st.pyplot(fig2)    

    col3, col4 = st.columns(2)
    with col3:
        fig3= px.pie(
            df_original,
            names="Churn",
            title="Overall Distribution of Churns",
            color_discrete_sequence=px.colors.qualitative.Pastel1,
    )
        st.plotly_chart(fig3, use_container_width=True)
    with col4:
            sunburst_data = chosen_subtype.groupby(["Contract Length", "Churn"]).size().reset_index(name="count")
            fig4= px.sunburst(
                sunburst_data,
                path=["Contract Length", "Churn"],
                values="count",
                color="Churn",
                color_discrete_sequence=px.colors.qualitative.Pastel_r,
    )
            st.plotly_chart(fig4, use_container_width=True)
        
    corr = df_original.corr(numeric_only=True)
    fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", title="Correlation Heatmap")
    st.plotly_chart(fig_corr, use_container_width=True)

#LDA
def grid_search(model, param, x, y):
    grid_search = GridSearchCV(
        estimator=model, 
        param_grid=param,
        scoring="accuracy",
        cv=3,
        verbose=2,
        n_jobs=-1
    )
    grid_search.fit(x, y)
    return grid_search

def class_report(model, x, x_test):
    pred = model.predict(x_test)
    return classification_report(y_test, pred, output_dict=x)

@st.cache_resource
def scaling_and_lda():
    x = df.drop(columns=["Churn"], axis=1)
    y = df["Churn"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    df_to_scale = df.loc[:, df.nunique() > 10].columns.to_list()
    preprocessor = ColumnTransformer(transformers=[
        ("num", MinMaxScaler(), df_to_scale)
        ], remainder='passthrough')

    pipeline = Pipeline(steps=[("scale", preprocessor), 
                               ("lda", LinearDiscriminantAnalysis(n_components=1))])
    
    X_train = pipeline.fit_transform(x_train, y_train)
    X_test = pipeline.transform(x_test)
    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = scaling_and_lda()

def lda_visualisation(df):
    if "df" not in st.session_state:
        st.session_state.df = df.copy()
    df = st.session_state.df
    X_train_vis = X_train.flatten()
    fig, ax = plt.subplots()
    sample_index = np.random.choice(len(X_train), 500, replace=False)
    # note to self: x_train is a numpy array while y_train is pandas/ thats why we use iloc
    sns.stripplot(x=X_train_vis[sample_index], hue=y_train.iloc[sample_index], ax=ax)
    st.pyplot(fig)

log_reg_params = {
    "C": [0.01, 0.1, 1, 10],
    "solver" : ["liblinear", "lbfgs"]
}
dt_params = {
    "max_depth": [None, 5, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}
rf_params = {
    "n_estimators": [50, 100],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt"]   
}
lr = LogisticRegression()
nb = DecisionTreeClassifier()
svc = RandomForestClassifier()

@st.cache_resource
def g_searching():
    lr_grid = grid_search(lr, log_reg_params, X_train, y_train)
    dt_grid = grid_search(nb, dt_params, X_train, y_train)
    rf_model = grid_search(svc, rf_params, X_train, y_train)
    return lr_grid, dt_grid, rf_model

@st.cache_resource
def classifier(_lr_grid, _dt_grid, _rf_model):
    clf = VotingClassifier(estimators=[
        ('lr', _lr_grid.best_estimator_),
        ('nb', _dt_grid.best_estimator_),
        ('svc', _rf_model.best_estimator_)], 
        voting='soft')
    clf.fit(X_train, y_train)
    final_report = class_report(clf, False, X_test)
    return final_report, clf

def nn_structure():
    dl_model = Sequential()
    dl_model.add(Dense(8, activation="relu", input_shape=(X_train.shape[1],)))
    dl_model.add(Dense(4, activation="relu"))
    dl_model.add(Dropout(0.5))
    dl_model.add(Dense(1, activation="sigmoid"))
    return dl_model

@st.cache_resource
def nn_classifier():
    early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True 
    )
    dl_model = nn_structure()
    dl_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    history = dl_model.fit(X_train, y_train, epochs=10, verbose=1, validation_split=0.1, callbacks=[early_stop])
    pred = ((dl_model.predict(X_test) > 0.5).astype(int))
    report = classification_report(y_test, pred, output_dict=False)
    return history, report, dl_model

def results():
    col1, col2 = st.columns(2)
    with col1:
        st.title("Results for Classifier")
        st.text(final_report)
    with col2:
        st.title("Result for Neural Network")
        st.text(report)

    st.title("Visualisation")

    col3, col4 = st.columns(2)
    with col3:
        probs_1 = clf.predict_proba(X_test)
        probs_2 = dl_model.predict(X_test)
        fig, ax = plt.subplots()
        fpr_1, tpr_1,_ = roc_curve(y_test, probs_1[:,1])
        roc_auc_1 = auc(fpr_1, tpr_1)
        plt.plot(fpr_1, tpr_1, lw=2, label=f"Voting Classifier - AUC : {roc_auc_1}")

        fpr_2, tpr_2,_= roc_curve(y_test, probs_2)
        roc_auc_2 = auc(fpr_2, tpr_2)
        plt.plot(fpr_2, tpr_2, lw=2, linestyle="--", label=f"Neural Network - : {roc_auc_2}")

        plt.plot([0, 1], [0, 1], "k--", lw=1)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve Comparison: ML vs DL")
        plt.legend(loc="lower right")
        plt.grid(True)
        st.pyplot(fig)

    with col4:
        fig_1, ax_1 = plt.subplots()
        plt.plot(history.history["accuracy"], label="training accuracy")
        plt.plot(history.history["val_accuracy"], label="validation accuracy", linestyle="--")
        plt.xlabel("epochs")
        plt.ylabel("accuracy")
        plt.title("training vs validation accuracy")
        plt.legend(loc="lower right")
        plt.grid(True)
        st.pyplot(fig_1)

    # saving the model

    # if roc_auc_1 > roc_auc_2:
    #     pickle.dump(clf, open("best_model.pkl", "wb"))
    # else:
    #     dl_model.save("neural_network.h5")      
    
if menu == "Outliers Handling":
    outliers_handling(df_original)
elif menu == "Visualisation":
    visualition()
elif menu == "LDA":
    lda_visualisation(df)
elif menu == "Training Results":
    history, report, dl_model = nn_classifier()
    lr_grid, dt_grid, rf_model = g_searching()
    final_report, clf = classifier(lr_grid, dt_grid, rf_model)
    results()