import pandas as pd
import os

# Base directory project (root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path data (raw & processed)
DATA_PATH = os.path.join(BASE_DIR, "data", "train.csv")
df = pd.read_csv(DATA_PATH)

print("Data awal:", df.shape)

# Handle missing values
# ======================
df["children"] = df["children"].fillna(0)
df["country"] = df["country"].fillna("Unknown")
df["agent"] = df["agent"].fillna(0)
df["company"] = df["company"].fillna(0)

# Data Type Conversion
# =====================
df["reservation_status_date"] = pd.to_datetime(df["reservation_status_date"])

# Mapping bulan ke angka
month_mapping = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8, "September": 9,
    "October": 10, "November": 11, "December": 12
}

df["arrival_month"] = df["arrival_date_month"].map(month_mapping)

# Remove Invalid Data
# ==================
df = df[df["adr"] >= 0]

# Feature Engineering
# ===================
df["total_stay_nights"] = (
    df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
)

df["total_guests"] = df["adults"] + df["children"] + df["babies"]

df["is_weekend_stay"] = (df["stays_in_weekend_nights"] > 0).astype(int)

df["has_deposit"] = (df["deposit_type"] != "No Deposit").astype(int)

df["is_direct_booking"] = (df["agent"] == 0).astype(int)

print("Data setelah cleaning:", df.shape)

# Save Processed Data
# ===================
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "processed", "booking_cleaned.csv")

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)

print("Data cleaned disimpan di:", OUTPUT_PATH)