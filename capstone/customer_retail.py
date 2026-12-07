
import pandas as pd
import os

# ==========================================
# M13: LOAD AND INSPECT DATASET
# ==========================================

df = pd.read_csv("data/capstone_retail.csv")

print("FIRST FIVE ROWS:")
print(df.head())

print("\nDATASET INFORMATION:")
df.info()

print("\nDESCRIPTIVE STATISTICS:")
print(df.describe(include="all"))

print("\nORIGINAL DATASET SHAPE:")
print(df.shape)

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())


# DATA QUALITY ISSUES OBSERVED:
#
# 1. Missing Order Date values.
# 2. Missing Region values.
# 3. Missing Quantity Sold values.
# 4. Unit Price stored as text with dollar signs.
# 5. Inconsistent capitalization in Product Category.
# 6. Misspelled categories, including Electronix and furnitu re.
# 7. Duplicate records.
# 8. Negative Unit Price values.
# 9. Zero Quantity Sold values.
# 10. Extremely large Quantity Sold values.
# 11. Potentially invalid dates.


# ==========================================
# M14: CLEAN DATA
# ==========================================

print("\nSTARTING DATA CLEANING...")

df = df.copy()

# Clean text columns
text_columns = [
    "Product Category",
    "Region",
    "Customer Segment"
]

for column in text_columns:
    df[column] = df[column].astype("string").str.strip()

# Standardize product categories
df["Product Category"] = df["Product Category"].str.title()

df["Product Category"] = df["Product Category"].replace({
    "Electronix": "Electronics",
    "Furnitu Re": "Furniture"
})

df["Product Category"] = df["Product Category"].fillna("Unknown")

# Convert dates
df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    errors="coerce"
)

# Convert unit price to numeric
df["Unit Price"] = (
    df["Unit Price"]
    .astype("string")
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)

df["Unit Price"] = pd.to_numeric(
    df["Unit Price"],
    errors="coerce"
)

# Convert quantity to numeric
df["Quantity Sold"] = pd.to_numeric(
    df["Quantity Sold"],
    errors="coerce"
)

# Handle missing values
print("\nMISSING VALUES BEFORE CLEANING:")
print(df.isnull().sum())

df = df.dropna(subset=["Order Date", "Unit Price"])

df["Quantity Sold"] = df["Quantity Sold"].fillna(
    df["Quantity Sold"].median()
)

df["Region"] = df["Region"].fillna("Unknown")

# Handle negative and zero prices
print("\nNEGATIVE OR ZERO UNIT PRICES:")
print(df[df["Unit Price"] <= 0])

df = df[df["Unit Price"] > 0]

# Handle zero quantities
print("\nZERO QUANTITY RECORDS:")
print(df[df["Quantity Sold"] == 0])

df = df[df["Quantity Sold"] != 0]

# Check future dates
print("\nFUTURE ORDER DATES:")
print(df[df["Order Date"] > pd.Timestamp.today()])

df = df[df["Order Date"] <= pd.Timestamp.today()]

# Remove duplicate records
print("\nDUPLICATES BEFORE REMOVAL:")
print(df.duplicated().sum())

df = df.drop_duplicates()

# ==========================================
# INVESTIGATE EXTREME QUANTITIES
# ==========================================

print("\nEXTREMELY LARGE QUANTITIES:")
print(
    df[df["Quantity Sold"] > 100][
        ["Order Date", "Product Category", "Region",
         "Unit Price", "Quantity Sold"]
    ].to_string(index=False)
)

# Save suspicious transactions separately
suspicious_transactions = df[
    df["Quantity Sold"] > 100
].copy()

os.makedirs("data", exist_ok=True)

suspicious_transactions.to_csv(
    "data/suspicious_transactions.csv",
    index=False
)

print("\nNUMBER OF SUSPICIOUS TRANSACTIONS:")
print(len(suspicious_transactions))

# Remove the three 9,999-unit transactions
# from the primary analysis because they are
# extreme compared with the rest of the dataset.

df = df[df["Quantity Sold"] <= 100].copy()

# ==========================================
# CREATE REVENUE AND DATE COLUMNS
# ==========================================

df["Revenue"] = df["Unit Price"] * df["Quantity Sold"]

df["Month"] = df["Order Date"].dt.month_name()
df["Year"] = df["Order Date"].dt.year
df["Quarter"] = df["Order Date"].dt.quarter

# ==========================================
# CHECK CLEANED DATA
# ==========================================

print("\nFINAL CLEANED DATASET SHAPE:")
print(df.shape)

print("\nCLEANED DATA TYPES:")
print(df.dtypes)

print("\nMISSING VALUES AFTER CLEANING:")
print(df.isnull().sum())

print("\nPRODUCT CATEGORY COUNTS:")
print(df["Product Category"].value_counts())

print("\nREGION COUNTS:")
print(df["Region"].value_counts())

print("\nREMAINING DUPLICATES:")
print(df.duplicated().sum())

print("\nNEGATIVE REVENUE RECORDS:")
print(df[df["Revenue"] < 0])

# ==========================================
# M15: BUSINESS ANALYSIS
# ==========================================

print("\nREVENUE BY REGION:")
print(
    df.groupby("Region")["Revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\nREVENUE BY PRODUCT CATEGORY:")
print(
    df.groupby("Product Category")["Revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\nMONTHLY REVENUE:")

monthly_revenue = df.groupby("Month")["Revenue"].sum()

month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

monthly_revenue = monthly_revenue.reindex(month_order)

print(monthly_revenue)

print("\nREVENUE BY CUSTOMER SEGMENT:")
print(
    df.groupby("Customer Segment")["Revenue"]
    .sum()
    .sort_values(ascending=False)
)

# Summary statistics
print("\nSUMMARY STATISTICS")

print("Total transactions:", len(df))
print("Total revenue:", round(df["Revenue"].sum(), 2))
print("Average revenue per transaction:", round(df["Revenue"].mean(), 2))

print(
    "Highest revenue region:",
    df.groupby("Region")["Revenue"].sum().idxmax()
)

print(
    "Highest revenue category:",
    df.groupby("Product Category")["Revenue"].sum().idxmax()
)

print(
    "Highest revenue customer segment:",
    df.groupby("Customer Segment")["Revenue"].sum().idxmax()
)

# ==========================================
# EXPORT CLEANED DATA AND CHART FILES
# ==========================================

os.makedirs("charts", exist_ok=True)

df.to_csv("data/clean_data.csv", index=False)

df.groupby("Region")["Revenue"].sum().reset_index().to_csv(
    "charts/revenue_by_region.csv", index=False
)

df.groupby("Product Category")["Revenue"].sum().reset_index().to_csv(
    "charts/revenue_by_category.csv", index=False
)

monthly_revenue.reset_index().to_csv(
    "charts/monthly_revenue.csv", index=False
)

df.groupby("Customer Segment")["Revenue"].sum().reset_index().to_csv(
    "charts/revenue_by_segment.csv", index=False
)

print("\nSUCCESS!")
print("Cleaned data saved to data/clean_data.csv")
print("Suspicious transactions saved to data/suspicious_transactions.csv")
print("Chart data saved in the charts folder.")
