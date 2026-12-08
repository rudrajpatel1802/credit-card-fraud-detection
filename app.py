
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# ==========================================
# 2. LOAD SAVED MODEL
# ==========================================

@st.cache_resource
def load_model():

    model_info = joblib.load("fraud_detection_complete.pkl")

    return model_info


model_info = load_model()

model = model_info['model']
scaler = model_info['scaler']
threshold = model_info['threshold']


# ==========================================
# 3. APPLICATION HEADER
# ==========================================

st.title("💳 Credit Card Fraud Detection System")

st.write(
    "An ML-powered application that identifies "
    "potentially fraudulent credit card transactions."
)

st.divider()


# ==========================================
# 4. CSV FILE UPLOAD
# ==========================================

st.subheader("Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload your transaction CSV file",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(),
            use_container_width=True
        )

        st.write("Dataset Shape:", df.shape)

        # ==========================================
        # 5. PREDICTION BUTTON
        # ==========================================

        if st.button("🔍 Predict Fraud", type="primary"):

            # Keep actual labels separate from model inputs
            actual_class = None

            if 'Class' in df.columns:
                actual_class = df['Class'].copy()
                input_df = df.drop(columns=['Class']).copy()
            else:
                input_df = df.copy()

            # ==========================================
            # 6. VALIDATE INPUT FEATURES
            # ==========================================

            if hasattr(scaler, 'feature_names_in_'):

                expected_features = list(
                    scaler.feature_names_in_
                )

            else:

                expected_features = [
                    'Time',
                    *[f'V{i}' for i in range(1, 29)],
                    'Amount'
                ]

            missing_columns = [
                col for col in expected_features
                if col not in input_df.columns
            ]

            extra_columns = [
                col for col in input_df.columns
                if col not in expected_features
            ]

            if missing_columns or extra_columns:

                st.error("Incorrect dataset columns!")

                if missing_columns:
                    st.write("Missing columns:", missing_columns)

                if extra_columns:
                    st.write("Unexpected columns:", extra_columns)

                st.stop()

            # Arrange columns in training order
            input_df = input_df[expected_features]

            # Check numeric data
            input_df = input_df.apply(
                pd.to_numeric,
                errors='coerce'
            )

            if input_df.isnull().any().any():

                st.error(
                    "Dataset contains missing or non-numeric "
                    "feature values. Please clean your CSV."
                )

                st.stop()

            # ==========================================
            # 7. SCALE INPUT DATA
            # ==========================================

            X_scaled = scaler.transform(input_df)

            # ==========================================
            # 8. PREDICT FRAUD PROBABILITIES
            # ==========================================

            probabilities = model.predict_proba(X_scaled)[:, 1]

            # Apply selected threshold
            predictions = (
                probabilities >= threshold
            ).astype(int)

            # ==========================================
            # 9. CREATE RESULTS DATAFRAME
            # ==========================================

            results = df.copy()

            results.insert(
                0,
                'Transaction_ID',
                range(1, len(results) + 1)
            )

            results['Fraud_Probability (%)'] = (
                probabilities * 100
            ).round(2)

            results['Prediction'] = [
                'Fraud' if p == 1 else 'Normal'
                for p in predictions
            ]

            # Keep actual labels separate from predictions
            if actual_class is not None:

                results['Actual_Class'] = (
                    actual_class.to_numpy()
                )

            # ==========================================
            # 10. PREDICTION SUMMARY
            # ==========================================

            st.divider()

            st.header("📊 Prediction Summary")

            total_transactions = len(results)

            fraud_count = int(predictions.sum())

            normal_count = (
                total_transactions - fraud_count
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Transactions",
                f"{total_transactions:,}"
            )

            col2.metric(
                "Fraud Detected",
                f"{fraud_count:,}"
            )

            col3.metric(
                "Normal Transactions",
                f"{normal_count:,}"
            )

            # ==========================================
            # 11. DISPLAY FRAUDULENT TRANSACTIONS
            # ==========================================

            st.divider()

            st.header("🚨 Fraudulent Transactions")

            fraud_transactions = results[
                results['Prediction'] == 'Fraud'
            ].copy()

            if not fraud_transactions.empty:

                st.warning(
                    f"{fraud_count:,} potentially fraudulent "
                    "transactions detected!"
                )

                display_columns = [
                    'Transaction_ID',
                    'Amount',
                    'Fraud_Probability (%)',
                    'Prediction'
                ]

                if actual_class is not None:
                    display_columns.append('Actual_Class')

                st.dataframe(
                    fraud_transactions[display_columns],
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    label="Download Fraudulent Transactions",
                    data=fraud_transactions.to_csv(
                        index=False
                    ).encode('utf-8'),
                    file_name="fraudulent_transactions.csv",
                    mime="text/csv"
                )

            else:

                st.success(
                    "No potentially fraudulent transactions detected!"
                )

            # ==========================================
            # 12. DISPLAY ALL TRANSACTIONS
            # ==========================================

            st.divider()

            st.header("📋 All Transaction Predictions")

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )

            # ==========================================
            # 13. DOWNLOAD COMPLETE RESULTS
            # ==========================================

            st.download_button(
                label="📥 Download All Prediction Results",
                data=results.to_csv(
                    index=False
                ).encode('utf-8'),
                file_name="fraud_prediction_results.csv",
                mime="text/csv"
            )

            st.caption(
                f"Classification threshold used: {threshold}"
            )

    except Exception as e:

        st.error(f"An error occurred: {e}")


else:

    st.info(
        "Please upload a CSV file to begin fraud detection."
    )
