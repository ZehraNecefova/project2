# frontend/app.py
import streamlit as st
import pandas as pd
import requests
import time
from io import BytesIO

st.set_page_config(page_title="ML Predictor", layout="wide")

# Backend URL
API_URL = "http://localhost:8000/predict"  # əgər Docker Compose istifadə etsəniz "http://backend:8000/predict"

def load_df(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Load CSV, Excel or Parquet file into DataFrame"""
    bio = BytesIO(file_bytes)
    if filename.endswith(".csv"):
        return pd.read_csv(bio)
    elif filename.endswith((".xlsx", ".xls")):
        return pd.read_excel(bio)
    elif filename.endswith(".parquet"):
        return pd.read_parquet(bio)
    else:
        st.error("Unsupported file format! Use CSV, Excel or Parquet.")
        return None

def send_row_to_api(row: pd.Series) -> float:
    """Send a single row as dict to backend and get prediction"""
    features = row.to_dict()
    try:
        resp = requests.post(API_URL, json=features)
        if resp.status_code == 200:
            data = resp.json()
            # Backend tək predikşn və ya list qaytara bilər
            if "prediction" in data:
                return data["prediction"]
            elif "predictions" in data and len(data["predictions"]) > 0:
                return data["predictions"][0]
        else:
            st.error(f"API Error: {resp.status_code} {resp.text}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"Network error: {e}")
        return None

def main():
    st.title("🤖 ML Model Predictor")
    st.markdown("Upload your dataset (CSV, Excel, or Parquet) to get predictions from backend.")

    uploaded_file = st.file_uploader(
        "Choose a CSV, Excel, or Parquet file",
        type=["csv", "xlsx", "xls", "parquet"]
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        df = load_df(file_bytes, uploaded_file.name)

        if df is not None:
            st.markdown("### Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)
            st.write(f"Rows: {len(df)}, Columns: {len(df.columns)}")

            if st.button("🚀 Generate Predictions"):
                st.info("Sending data to backend...")
                start_time = time.time()
                predictions = []
                for _, row in df.iterrows():
                    pred = send_row_to_api(row)
                    predictions.append(pred)

                df["Prediction"] = predictions
                st.success(f"Predictions generated in {round(time.time() - start_time, 2)}s")
                
                st.markdown("### Predictions")
                st.dataframe(df, use_container_width=True)

                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Predictions (CSV)",
                    data=csv,
                    file_name=f"predictions_{int(time.time())}.csv",
                    mime="text/csv"
                )

if __name__ == "__main__":
    main()
