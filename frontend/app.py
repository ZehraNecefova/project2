# frontend/app.py
import streamlit as st
import pandas as pd
import requests
import time
from io import BytesIO

st.set_page_config(page_title="ML Predictor", layout="wide")

API_URL = "http://localhost:8000/predict"

def load_df(file_bytes: bytes, filename: str) -> pd.DataFrame:
    bio = BytesIO(file_bytes)
    if filename.endswith(".csv"):
        return pd.read_csv(bio)
    elif filename.endswith((".xlsx", ".xls")):
        return pd.read_excel(bio)
    elif filename.endswith(".parquet"):
        return pd.read_parquet(bio)
    else:
        st.error("❌ Unsupported file format! Use CSV, Excel or Parquet.")
        return None

def send_row_to_api(row: pd.Series) -> float:
    features = row.to_dict()
    try:
        resp = requests.post(API_URL, json=features)
        if resp.status_code == 200:
            data = resp.json()
            return data.get("prediction") or (data.get("predictions")[0] if data.get("predictions") else None)
        else:
            st.error(f"⚠️ API Error: {resp.status_code} {resp.text}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"⚠️ Network error: {e}")
        return None

def main():
    st.markdown("<h1 style='text-align: center; color: #4CAF50;'>🤖 ML Model Predictor</h1>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("Upload your dataset (CSV, Excel, or Parquet) below and generate predictions from the backend.")

    uploaded_file = st.file_uploader(
        "📁 Choose a file",
        type=["csv", "xlsx", "xls", "parquet"]
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        df = load_df(file_bytes, uploaded_file.name)

        if df is not None:
            st.markdown("### 🗂 Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)
            st.info(f"Rows: {len(df)}, Columns: {len(df.columns)}")

            if st.button("🚀 Generate Predictions"):
                st.info("Sending data to backend...")
                start_time = time.time()
                predictions = []
                progress_bar = st.progress(0)

                for i, (_, row) in enumerate(df.iterrows(), 1):
                    pred = send_row_to_api(row)
                    predictions.append(pred)
                    progress_bar.progress(i / len(df))

                df["Prediction"] = predictions
                st.success(f"✅ Predictions generated in {round(time.time() - start_time, 2)}s")
                
                st.markdown("### 📊 Predictions Preview")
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
