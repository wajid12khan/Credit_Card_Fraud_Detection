import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model
model = joblib.load("credit_card_fraud_model.pkl")

# Page config
st.set_page_config(
    page_title="Fraud Detection System",
        page_icon="💳",
            layout="wide"
            )

            st.title("💳 Credit Card Fraud Detection System")

            st.sidebar.header("Select Input Method")

            option = st.sidebar.radio(
                "Choose Option:",
                    ["Manual Entry", "CSV Upload"]
                    )

                    # =========================
                    # MANUAL ENTRY SECTION
                    # =========================
                    if option == "Manual Entry":

                        st.subheader("Enter Transaction Details Manually")

                            input_data = []

                                col1, col2 = st.columns(2)

                                    with col1:
                                            time = st.number_input("Time", value=0.0)
                                                    input_data.append(time)

                                                            for i in range(1, 15):
                                                                        val = st.number_input(f"V{i}", value=0.0)
                                                                                    input_data.append(val)

                                                                                        with col2:
                                                                                                for i in range(15, 29): # <-- Fixed indent here
                                                                                                            val = st.number_input(f"V{i}", value=0.0)
                                                                                                                        input_data.append(val)

                                                                                                                                amount = st.number_input("Amount", value=0.0)
                                                                                                                                        input_data.append(amount)

                                                                                                                                            if st.button("Predict Fraud"):

                                                                                                                                                    input_array = np.array(input_data).reshape(1, -1)

                                                                                                                                                            prediction = model.predict(input_array)[0]
                                                                                                                                                                    probability = model.predict_proba(input_array)[0][1]

                                                                                                                                                                            st.subheader("Result")

                                                                                                                                                                                    if prediction == 1:
                                                                                                                                                                                                st.error(f"⚠ Fraud Detected\nProbability: {probability:.2%}")
                                                                                                                                                                                                        else:
                                                                                                                                                                                                                    st.success(f"✅ Genuine Transaction\nFraud Probability: {probability:.2%}")

                                                                                                                                                                                                                    # =========================
                                                                                                                                                                                                                    # CSV UPLOAD SECTION
                                                                                                                                                                                                                    # =========================
                                                                                                                                                                                                                    else:

                                                                                                                                                                                                                        st.subheader("Upload CSV File for Batch Prediction")

                                                                                                                                                                                                                            uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

                                                                                                                                                                                                                                if uploaded_file is not None:

                                                                                                                                                                                                                                        df = pd.read_csv(uploaded_file)

                                                                                                                                                                                                                                                st.write("Preview of Data:")
                                                                                                                                                                                                                                                        st.dataframe(df.head())

                                                                                                                                                                                                                                                                if st.button("Run Prediction"):

                                                                                                                                                                                                                                                                            predictions = model.predict(df)
                                                                                                                                                                                                                                                                                        probabilities = model.predict_proba(df)[:, 1]

                                                                                                                                                                                                                                                                                                    df["Prediction"] = predictions
                                                                                                                                                                                                                                                                                                                df["Fraud_Probability"] = probabilities

                                                                                                                                                                                                                                                                                                                            df["Result"] = df["Prediction"].map({
                                                                                                                                                                                                                                                                                                                                            0: "Genuine",
                                                                                                                                                                                                                                                                                                                                                            1: "Fraud"
                                                                                                                                                                                                                                                                                                                                                                        })

                                                                                                                                                                                                                                                                                                                                                                                    st.subheader("Prediction Results")
                                                                                                                                                                                                                                                                                                                                                                                                st.dataframe(df)

                                                                                                                                                                                                                                                                                                                                                                                                            # Summary
                                                                                                                                                                                                                                                                                                                                                                                                                        fraud_count = (df["Prediction"] == 1).sum()
                                                                                                                                                                                                                                                                                                                                                                                                                                    genuine_count = (df["Prediction"] == 0).sum()

                                                                                                                                                                                                                                                                                                                                                                                                                                                st.subheader("Summary")

                                                                                                                                                                                                                                                                                                                                                                                                                                                            col1, col2, col3 = st.columns(3)

                                                                                                                                                                                                                                                                                                                                                                                                                                                                        col1.metric("Total Transactions", len(df))
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    col2.metric("Fraud Transactions", fraud_count)
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                col3.metric("Genuine Transactions", genuine_count)

                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            # Bar chart
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        chart_data = pd.DataFrame({
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        "Count": [genuine_count, fraud_count]
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    }, index=["Genuine", "Fraud"])

                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                st.bar_chart(chart_data)

                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            # Download result
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        csv = df.to_csv(index=False).encode("utf-8")

                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    st.download_button(
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    "📥 Download Results",
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    csv,
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    "fraud_predictions.csv",
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    "text/csv"
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                )