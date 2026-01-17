# ---------------------------------------------------------------
# 📊 ADVANCED CUSTOMER CHURN & DATA ANALYSIS WEB APP
# Mini Project | Data Warehousing and Data Mining

# ---------------------------------------------------------------

import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ---------------------- PAGE CONFIG ----------------------
st.set_page_config(
    page_title="Customer Churn Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------------- CUSTOM CSS ----------------------
st.markdown("""
<style>
.main { background-color: #f4f6f9; }
h1, h2, h3 { color: #2c3e50; }
.block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ---------------------- HEADER ----------------------
st.markdown("""
<div style="background: linear-gradient(90deg, #0f2027, #203a43, #2c5364);
padding:25px; border-radius:15px; text-align:center">
<h1 style="color:white;">📊 Customer Churn Analytics Dashboard</h1>
<p style="color:#dcdde1; font-size:16px">
Mini Project | Data Warehousing & Data Mining<br>
</p>
</div>
""", unsafe_allow_html=True)

st.write("")

# ---------------------- SIDEBAR ----------------------
st.sidebar.header("⚙ Configuration Panel")
st.sidebar.markdown("Upload dataset and select model settings")

uploaded_file = st.sidebar.file_uploader("📂 Upload CSV Dataset", type=["csv"])

# ---------------------- MAIN APP ----------------------
if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.success("✅ Dataset loaded successfully")

    # ---------------------- DATA OVERVIEW ----------------------
    st.subheader("📋 Dataset Overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Rows", data.shape[0])
    c2.metric("Total Columns", data.shape[1])
    c3.metric("Missing Values", int(data.isnull().sum().sum()))

    with st.expander("🔍 View Sample Data"):
        st.dataframe(data.head())

    # ---------------------- DATA CLEANING ----------------------
    st.subheader("🧹 Data Cleaning & Preprocessing")
    st.write("• Removed missing values\n• Encoded categorical features")

    data = data.dropna()

    encoder = LabelEncoder()
    for col in data.select_dtypes(include='object').columns:
        data[col] = encoder.fit_transform(data[col].astype(str))

    # ---------------------- TARGET SELECTION ----------------------
    target_col = st.sidebar.selectbox("🎯 Select Target Column", data.columns)

    if target_col:
        X = data.drop(target_col, axis=1)
        y = data[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model_choice = st.sidebar.radio(
            "🤖 Select Machine Learning Model",
            ["Logistic Regression", "Random Forest"]
        )

        model = LogisticRegression(max_iter=500) if model_choice == "Logistic Regression" \
            else RandomForestClassifier(n_estimators=100, random_state=42)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # ---------------------- MODEL PERFORMANCE ----------------------
        st.subheader("📈 Model Performance")
        acc = accuracy_score(y_test, y_pred)
        st.metric("Accuracy", f"{acc*100:.2f}%")

        colA, colB = st.columns(2)

        with colA:
            st.markdown("### 🔢 Confusion Matrix")
            fig, ax = plt.subplots()
            sns.heatmap(confusion_matrix(y_test, y_pred),
                        annot=True, fmt='d', cmap='Blues', ax=ax)
            st.pyplot(fig)

        with colB:
            st.markdown("### 📄 Classification Report")
            st.text(classification_report(y_test, y_pred))

        # ---------------------- VISUAL INSIGHTS ----------------------
        st.subheader("📊 Data Visualization")
        tab1, tab2 = st.tabs(["Target Distribution", "Correlation Heatmap"])

        with tab1:
            fig1, ax1 = plt.subplots()
            sns.countplot(x=target_col, data=data, palette="Set2", ax=ax1)
            st.pyplot(fig1)

        with tab2:
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            sns.heatmap(data.corr(), cmap="coolwarm", ax=ax2)
            st.pyplot(fig2)

        # ---------------------- FEATURE IMPORTANCE ----------------------
        if model_choice == "Random Forest":
            st.subheader("🌳 Top Important Features")
            importances = pd.Series(model.feature_importances_, index=X.columns)
            st.bar_chart(importances.sort_values(ascending=False).head(10))

        # ---------------------- DOWNLOAD RESULTS ----------------------
        st.subheader("⬇ Download Prediction Results")
        results = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
        st.download_button(
            "Download CSV",
            results.to_csv(index=False).encode("utf-8"),
            "churn_predictions.csv"
        )

        st.success("🎉 Analysis completed successfully!")

else:
    st.info("👈 Upload a CSV file from the sidebar to begin analysis")

# ---------------------- FOOTER ----------------------
st.markdown("""
<hr>
<p style="text-align:center; color:gray">
© 2025 | Customer Churn Analytics Dashboard | Developed by Srujan R
</p>
""", unsafe_allow_html=True)
