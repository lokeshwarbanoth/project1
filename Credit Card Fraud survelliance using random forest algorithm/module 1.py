import numpy as np
import pandas as pd
import warnings
from sklearn.preprocessing import LabelEncoder

# Suppress warnings
warnings.filterwarnings('ignore')

# Load dataset
data = pd.read_csv('creditcard.csv')

# Initial look at the dataset
print("Initial Data Preview:")
print(data.head())
print("\nShape of dataset:", data.shape)
print("\nColumns:", data.columns)

# Drop irrelevant columns if present
if 'TransactionDate' in data.columns:
    del data['TransactionDate']

if 'Merchant_id' in data.columns:
    del data['Merchant_id']

# Drop rows with missing values
df = data.dropna()
print("\nShape after dropping null values:", df.shape)
print("\nStatistical Summary:\n", df.describe())

# Dataset structure and information
print("\nRemaining Columns:", df.columns)
print("\nDataset Info:")
df.info()

# Check for duplicates and missing values
print("\nNumber of duplicate rows:", df.duplicated().sum())
print("\nMissing values per column:\n", df.isnull().sum())

# Unique values in selected columns
for col in ['isForeignTransaction', 'TransactionAmount', 'isHighRiskCountry', 'DailyChargebackAvgAmt']:
    if col in df.columns:
        print(f"\nUnique values in '{col}':", df[col].unique())

# Categorical summary for selected columns
cat_cols = ['isFradulent', '6_MonthAvgChbkAmt', 'AverageAmountTransactionDay']
for col in cat_cols:
    if col in df.columns:
        print(f"\nCategorical Summary - {col}:\n", df[col].describe())

# Value counts for specific columns
for col in ['6_MonthChbkFreq', '6_MonthAvgChbkAmt']:
    if col in df.columns:
        print(f"\n{col} value counts:\n", df[col].value_counts())

# Correlation matrix
print("\nCorrelation Matrix:\n", df.corr())

# Choose categorical columns to encode (exclude continuous numerical values)
var_mod = [
    'AverageAmountTransactionDay', 'Is_declined', 'TotalNumberOfDeclinesDay',
    'isForeignTransaction', 'isHighRiskCountry',
    'DailyChargebackAvgAmt', '6_MonthAvgChbkAmt', '6_MonthChbkFreq',
    'isFradulent'  # corrected spelling
]

# Initialize LabelEncoder
le = LabelEncoder()
for col in var_mod:
    if df[col].dtype == 'object' or df[col].nunique() <= 20:
        df[col] = le.fit_transform(df[col].astype(str))

# Preview encoded data
print("\nFirst 10 records after encoding:\n", df.head(10))
print("\nNull values after encoding:\n", df.isnull().sum())
print("\nLast 10 records:\n", df.tail(10))