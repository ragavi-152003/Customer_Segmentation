import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="wide"
)

st.title("Customer Segmentation and Spending Behaviour Prediction")
st.write("Machine Learning Based Customer Analysis System")

# --------------------------------
# LOAD DATASET
# --------------------------------

@st.cache_data
def load_data():
    data = pd.read_csv("Mall_Customers.csv")
    return data

try:
    df = load_data()
except FileNotFoundError:
    st.error("Mall_Customers.csv not found. Place the CSV file in the project folder.")
    st.stop()

# --------------------------------
# DATA PREPROCESSING
# --------------------------------

income_col = "Annual Income (k$)"
score_col = "Spending Score (1-100)"

df = df.dropna(subset=["Age", income_col, score_col]).copy()

# Create spending categories
def spending_category(score):
    if score < 40:
        return "Low"
    elif score < 70:
        return "Medium"
    else:
        return "High"

df["Spending Category"] = df[score_col].apply(spending_category)

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("Navigation")

menu = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Dataset",
        "Data Visualization",
        "Linear Regression",
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "K-Means Clustering",
        "Customer Prediction"
    ]
)

# --------------------------------
# DASHBOARD
# --------------------------------

if menu == "Dashboard":

    st.header("Customer Analysis Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", len(df))
    col2.metric("Average Age", round(df["Age"].mean(), 2))
    col3.metric("Average Spending Score", round(df[score_col].mean(), 2))

    st.subheader("Customer Dataset Overview")

    st.dataframe(df, use_container_width=True)

    st.subheader("Spending Category Distribution")

    fig, ax = plt.subplots()

    sns.countplot(
        data=df,
        x="Spending Category",
        order=["Low", "Medium", "High"],
        ax=ax
    )

    ax.set_title("Customer Spending Categories")

    st.pyplot(fig)
    plt.close(fig)

# --------------------------------
# DATASET
# --------------------------------

elif menu == "Dataset":

    st.header("Customer Dataset")

    st.write("First 10 Customer Records")

    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Dataset Information")

    st.write("Total Rows:", len(df))
    st.write("Total Columns:", len(df.columns))

    st.subheader("Statistical Description")

    st.write(df.describe())

# --------------------------------
# DATA VISUALIZATION
# --------------------------------

elif menu == "Data Visualization":

    st.header("Customer Data Visualization")

    fig, ax = plt.subplots()

    sns.scatterplot(
        data=df,
        x=income_col,
        y=score_col,
        hue="Gender",
        ax=ax
    )

    ax.set_title("Annual Income vs Spending Score")

    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots()

    sns.histplot(
        data=df,
        x="Age",
        bins=15,
        kde=True,
        ax=ax
    )

    ax.set_title("Customer Age Distribution")

    st.pyplot(fig)
    plt.close(fig)

# --------------------------------
# LINEAR REGRESSION
# --------------------------------

elif menu == "Linear Regression":

    st.header("Linear Regression")

    st.write("Predict customer spending score using age and annual income.")

    X = df[["Age", income_col]]
    y = df[score_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "MAE",
        round(mean_absolute_error(y_test, predictions), 2)
    )

    col2.metric(
        "MSE",
        round(mean_squared_error(y_test, predictions), 2)
    )

    col3.metric(
        "R2 Score",
        round(r2_score(y_test, predictions), 2)
    )

    result = pd.DataFrame({
        "Actual Spending Score": y_test.values,
        "Predicted Spending Score": np.round(predictions, 2)
    })

    st.subheader("Prediction Results")

    st.dataframe(result, use_container_width=True)

    fig, ax = plt.subplots()

    ax.scatter(y_test, predictions)

    ax.set_xlabel("Actual Score")
    ax.set_ylabel("Predicted Score")
    ax.set_title("Actual vs Predicted Spending Score")

    st.pyplot(fig)
    plt.close(fig)

# --------------------------------
# LOGISTIC REGRESSION
# --------------------------------

elif menu == "Logistic Regression":

    st.header("Logistic Regression")

    st.write("Classify customers into Low, Medium and High spending categories.")

    X = df[["Age", income_col]]
    y = df["Spending Category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, predictions)

    st.metric("Classification Accuracy", f"{accuracy * 100:.2f}%")

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(pd.DataFrame(report).transpose())

    fig, ax = plt.subplots()

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=["Low", "Medium", "High"]
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low", "Medium", "High"],
        yticklabels=["Low", "Medium", "High"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

# --------------------------------
# DECISION TREE
# --------------------------------

elif menu == "Decision Tree":

    st.header("Decision Tree Classification")

    X = df[["Age", income_col]]
    y = df["Spending Category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = DecisionTreeClassifier(
        max_depth=4,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    st.metric("Decision Tree Accuracy", f"{accuracy * 100:.2f}%")

    st.subheader("Prediction Results")

    result = pd.DataFrame({
        "Actual Category": y_test.values,
        "Predicted Category": predictions
    })

    st.dataframe(result, use_container_width=True)

    fig, ax = plt.subplots(figsize=(12, 7))

    from sklearn.tree import plot_tree

    plot_tree(
        model,
        feature_names=["Age", "Annual Income"],
        class_names=model.classes_,
        filled=True,
        rounded=True,
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

# --------------------------------
# RANDOM FOREST
# --------------------------------

elif menu == "Random Forest":

    st.header("Random Forest Classification")

    X = df[["Age", income_col]]
    y = df["Spending Category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    st.metric("Random Forest Accuracy", f"{accuracy * 100:.2f}%")

    st.subheader("Feature Importance")

    importance = pd.DataFrame({
        "Feature": ["Age", "Annual Income"],
        "Importance": model.feature_importances_
    })

    st.dataframe(importance)

    fig, ax = plt.subplots()

    sns.barplot(
        data=importance,
        x="Feature",
        y="Importance",
        ax=ax
    )

    ax.set_title("Feature Importance")

    st.pyplot(fig)
    plt.close(fig)

# --------------------------------
# K-MEANS CLUSTERING
# --------------------------------

elif menu == "K-Means Clustering":

    st.header("K-Means Customer Segmentation")

    st.write("Group customers based on annual income and spending score.")

    X = df[[income_col, score_col]]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    k = st.slider(
        "Select Number of Clusters",
        min_value=2,
        max_value=10,
        value=5
    )

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    df_cluster = df.copy()

    df_cluster["Cluster"] = model.fit_predict(X_scaled)

    st.subheader("Customer Cluster Distribution")

    st.write(df_cluster["Cluster"].value_counts().sort_index())

    fig, ax = plt.subplots()

    sns.scatterplot(
        data=df_cluster,
        x=income_col,
        y=score_col,
        hue="Cluster",
        palette="viridis",
        s=80,
        ax=ax
    )

    centers = scaler.inverse_transform(model.cluster_centers_)

    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        color="red",
        marker="X",
        s=200,
        label="Centroids"
    )

    ax.set_title("Customer Segmentation Using K-Means")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Segmented Customer Data")

    st.dataframe(df_cluster, use_container_width=True)

# --------------------------------
# CUSTOMER PREDICTION
# --------------------------------

elif menu == "Customer Prediction":

    st.header("New Customer Prediction")

    age = st.number_input(
        "Enter Customer Age",
        min_value=18,
        max_value=100,
        value=25
    )

    income = st.number_input(
        "Enter Annual Income (k$)",
        min_value=1,
        max_value=200,
        value=50
    )

    st.write("Choose Prediction Algorithm")

    algorithm = st.selectbox(
        "Select Model",
        [
            "Linear Regression",
            "Logistic Regression",
            "Decision Tree",
            "Random Forest"
        ]
    )

    if st.button("Predict Customer Behaviour"):

        X = df[["Age", income_col]]
        y = df[score_col]

        if algorithm == "Linear Regression":

            scaler = StandardScaler()

            X_scaled = scaler.fit_transform(X)

            model = LinearRegression()

            model.fit(X_scaled, y)

            new_customer = pd.DataFrame({
                "Age": [age],
                income_col: [income]
            })

            new_scaled = scaler.transform(new_customer)

            prediction = model.predict(new_scaled)[0]

            prediction = np.clip(prediction, 1, 100)

            st.success(
                f"Predicted Spending Score: {prediction:.2f}"
            )

            st.info("Prediction is based on Linear Regression.")

        else:

            categories = df["Spending Category"]

            X_train, X_test, y_train, y_test = train_test_split(
                X, categories,
                test_size=0.2,
                random_state=42,
                stratify=categories
            )

            new_customer = pd.DataFrame({
                "Age": [age],
                income_col: [income]
            })

            if algorithm == "Logistic Regression":

                scaler = StandardScaler()

                X_train = scaler.fit_transform(X_train)

                new_customer = scaler.transform(new_customer)

                model = LogisticRegression(max_iter=1000)

            elif algorithm == "Decision Tree":

                model = DecisionTreeClassifier(
                    max_depth=4,
                    random_state=42
                )

            else:

                model = RandomForestClassifier(
                    n_estimators=100,
                    random_state=42
                )

            model.fit(X_train, y_train)

            prediction = model.predict(new_customer)[0]

            st.success(
                f"Predicted Spending Category: {prediction}"
            )

            st.info(f"Prediction is based on {algorithm}.")

st.sidebar.markdown("---")
st.sidebar.write("Customer Segmentation ML Project")