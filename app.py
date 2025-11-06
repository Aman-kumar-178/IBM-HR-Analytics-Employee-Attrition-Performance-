# ===============================
# 💼 HR Analytics Dashboard App
# ===============================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier

# --------------------------
# 🌟 Page Configuration
# --------------------------
st.set_page_config(page_title="HR Analytics Dashboard", page_icon="💼", layout="wide")

st.title("💼 HR Analytics: Employee Attrition & Performance")
st.markdown("""
Analyze employee data, predict attrition, and gain workforce insights using Machine Learning.
""")

# --------------------------
# 📤 File Upload Section
# --------------------------
st.sidebar.header("📁 Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload HR Analytics CSV File", type=["csv"])

# --------------------------
# If File Uploaded
# --------------------------
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Dataset uploaded successfully!")
    
    # Show Dataset Overview
    with st.expander("🔍 View Dataset Overview"):
        st.write("**First 5 Rows:**")
        st.dataframe(df.head())
        st.write(f"**Dataset Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
        st.write("**Missing Values per Column:**")
        st.dataframe(df.isnull().sum())

    # --------------------------
    # ⚙️ Data Preprocessing
    # --------------------------
    st.subheader("⚙️ Data Preprocessing")
    df = df.dropna()
    le = LabelEncoder()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = le.fit_transform(df[col])
    st.success("✅ Categorical features encoded successfully!")

    # Check target column
    if "Attrition" not in df.columns:
        st.error("❌ 'Attrition' column not found. Please check your dataset.")
    else:
        # Split Data
        X = df.drop("Attrition", axis=1)
        y = df["Attrition"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

        # --------------------------
        # 🧠 Model Training
        # --------------------------
        st.subheader("🧠 Model Training & Evaluation")
        model = XGBClassifier(eval_metric="logloss", random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred) * 100
        report = classification_report(y_test, y_pred, target_names=["No Attrition", "Attrition"], output_dict=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("🎯 Accuracy", f"{accuracy:.2f}%")
        col2.metric("✅ Precision (Attrition)", f"{report['Attrition']['precision']:.2f}")
        col3.metric("🔁 Recall (Attrition)", f"{report['Attrition']['recall']:.2f}")

        st.write("### 📄 Detailed Classification Report")
        st.dataframe(pd.DataFrame(report).transpose())

        # --------------------------
        # 📊 Feature Importance
        # --------------------------
        st.subheader("🔥 Feature Importance (Top Predictors)")
        feature_imp = pd.DataFrame({
            "Feature": X.columns,
            "Importance": model.feature_importances_
        }).sort_values(by="Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(feature_imp["Feature"], feature_imp["Importance"], color="teal")
        ax.set_xlabel("Importance Score")
        ax.set_ylabel("Feature")
        ax.set_title("Feature Importance (XGBoost)")
        st.pyplot(fig)

        # --------------------------
        # 📈 Data Visualization
        # --------------------------
        st.subheader("📊 Attrition Data Insights")

        colA, colB = st.columns(2)
        with colA:
            st.write("### Attrition Distribution")
            attrition_counts = df["Attrition"].value_counts()
            fig, ax = plt.subplots()
            ax.pie(attrition_counts, labels=["Stay", "Leave"], autopct="%1.1f%%", startangle=90, colors=["#2ecc71", "#e74c3c"])
            ax.axis("equal")
            st.pyplot(fig)

        with colB:
            if "MonthlyIncome" in df.columns:
                st.write("### Income vs Attrition")
                fig, ax = plt.subplots()
                ax.boxplot([df[df["Attrition"] == 0]["MonthlyIncome"], df[df["Attrition"] == 1]["MonthlyIncome"]],
                           labels=["Stay", "Leave"], patch_artist=True)
                ax.set_title("Monthly Income by Attrition")
                ax.set_ylabel("Income")
                st.pyplot(fig)

        # --------------------------
        # 🔮 Manual Prediction Section
        # --------------------------
        st.subheader("🔮 Predict Attrition for a New Employee")
        with st.form("prediction_form"):
            st.write("Enter employee details below:")
            cols = st.columns(3)
            input_data = {}
            for i, col_name in enumerate(X.columns):
                with cols[i % 3]:
                    val = st.number_input(f"{col_name}", value=float(X[col_name].mean()))
                    input_data[col_name] = val
            submit = st.form_submit_button("Predict")

        if submit:
            input_df = pd.DataFrame([input_data])
            prediction = model.predict(input_df)[0]
            if prediction == 1:
                st.error("⚠️ Employee may leave (Attrition detected)")
            else:
                st.success("✅ Employee likely to stay (No Attrition)")

        # --------------------------
        # 💡 Insights Section
        # --------------------------
        st.subheader("💡 Key Business Insights")
        st.markdown("""
        - Employees with **high overtime** and **low job satisfaction** are more likely to leave.  
        - **Younger and lower-income** employees show higher attrition.  
        - Improve **job satisfaction** and **reduce overtime** to retain key talent.  
        - Focus on retention of employees with **low experience** and **high stress levels**.
        """)

else:
    st.info("📤 Please upload your HR Analytics CSV file to get started.")
