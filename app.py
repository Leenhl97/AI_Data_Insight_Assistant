from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from openai import OpenAI
import os

# -----------------------------
# OpenAI Client
# -----------------------------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -----------------------------
# Session State Setup
# -----------------------------
if "model" not in st.session_state:
    st.session_state.model = None
    st.session_state.target = None
    st.session_state.training_done = False
    st.session_state.messages = []
    st.session_state.chat_open = False

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="AI Data Insight Assistant", layout="wide")
st.title("🤖 AI Smart Dataset Insight Generator")
st.write("Upload any CSV file and get automatic data insights.")

# -----------------------------
# File Upload
# -----------------------------
uploaded_file = st.file_uploader("Upload your dataset", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # Preview
    st.subheader("📌 Dataset Preview")
    st.dataframe(df.head())

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 Dataset Shape")
        st.write(f"Rows: {df.shape[0]}")
        st.write(f"Columns: {df.shape[1]}")
    with col2:
        st.subheader("⚠️ Missing Values")
        st.write(df.isnull().sum())

    st.subheader("📈 Statistical Summary")
    st.write(df.describe())

    # AI Insight
    st.subheader("📢 AI Generated Insight")
    num_rows, num_cols = df.shape
    total_missing = df.isnull().sum().sum()
    numeric_cols = df.select_dtypes(include=['number']).shape[1]
    categorical_cols = df.select_dtypes(include=['object']).shape[1]

    st.info(f"""
    This dataset contains {num_rows} rows and {num_cols} columns.
    It includes {numeric_cols} numeric features and {categorical_cols} categorical features.
    There are {total_missing} missing values in total.
    """)

    # Target
    target = st.selectbox("Select Target Column", df.columns)

    if target and st.button("🚀 Train Model"):

        unique_ratio = df[target].nunique() / len(df)

        if unique_ratio > 0.9:
            st.error("⚠️ The selected target looks like an ID column. Choose a meaningful target.")
            st.stop()

        with st.spinner("Training model... Please wait ⏳"):

            df_model = df.copy()

            for col in df_model.select_dtypes(include=['object']).columns:
                df_model[col] = df_model[col].astype('category').cat.codes

            df_model = df_model.dropna()

            X = df_model.drop(columns=[target])
            y = df_model[target]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            is_classification = df_model[target].nunique() <= 10

            if is_classification:
                model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)
                score = accuracy_score(y_test, predictions)
                metric_name = "Accuracy"
            else:
                model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)
                score = r2_score(y_test, predictions)
                metric_name = "R² Score"

            st.success("Model Trained Successfully 🎉")
            st.write(f"{metric_name}: {round(score, 3)}")

            st.session_state.model = model
            st.session_state.target = target
            st.session_state.training_done = True
            st.session_state.df = df

    # Correlation Heatmap
    st.subheader("🔥 Correlation Heatmap")
    plt.figure(figsize=(10,6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
    st.pyplot(plt)

# -----------------------------
# Floating Chat Button
# -----------------------------
chat_button = st.button("💬 AI Assistant", key="chat_toggle")

if chat_button:
    st.session_state.chat_open = not st.session_state.chat_open

# -----------------------------
# Chat Window
# -----------------------------
if st.session_state.chat_open and st.session_state.training_done:

    st.markdown("---")
    st.subheader("💬 Smart AI Assistant")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_input = st.chat_input("Ask about your dataset or model...")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):

                dataset_context = f"""
                Dataset rows: {st.session_state.df.shape[0]}
                Dataset columns: {st.session_state.df.shape[1]}
                Target column: {st.session_state.target}
                Model type: {type(st.session_state.model).__name__}
                """

                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a helpful AI data assistant. Explain results in simple language for non-technical users."},
                        {"role": "user", "content": dataset_context + "\nUser question: " + user_input}
                    ]
                )

                answer = response.choices[0].message.content
                st.write(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})