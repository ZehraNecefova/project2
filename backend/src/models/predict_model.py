import pandas as pd
import joblib
from io import BytesIO
from pathlib import Path

def main(file_content: bytes, filename: str = None):
    """
    Predict using the uploaded file bytes.
    Supports CSV, Excel, and Parquet.
    """
    # Validate filename
    if filename is None:
        raise ValueError("Filename is required to detect file type")

    # Detect file extension
    ext = filename.lower().split(".")[-1]
    bio = BytesIO(file_content)

    # Load data into DataFrame
    if ext == "csv":
        df_new = pd.read_csv(bio)
    elif ext in ["xlsx", "xls"]:
        df_new = pd.read_excel(bio)
    elif ext == "parquet":
        df_new = pd.read_parquet(bio)
    else:
        raise ValueError(f"Unsupported file type: {filename}")

    # Load your ML model
    MODEL_PATH = Path(__file__).parent / "best_model.pkl"
    model = joblib.load(MODEL_PATH)
    # Generate predictions
    predictions = model.predict(df_new)

    # Convert to list for JSON serialization
    return predictions.tolist()


# Optional: for local testing
if __name__ == "__main__":
    with open("multisim_dataset.parquet", "rb") as f:
        file_bytes = f.read()
    preds = main(file_bytes, filename="multisim_dataset.parquet")
    print("Predictions:", preds)
