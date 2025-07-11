import pandas as p
import matplotlib.pyplot as plt
import seaborn as s
import numpy as np
import warnings
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# Read dataset
data = p.read_csv("creditcard.csv")

# Drop unnecessary columns
if 'Merchant_id' in data.columns:
    del data['Merchant_id']
if 'TransactionDate' in data.columns:
    del data['TransactionDate']

# Drop rows with missing values
df = data.dropna()

# Plot TransactionAmount histogram
df['TransactionAmount'].hist(figsize=(7, 6), color='b', alpha=0.7)
plt.xlabel('TransactionAmount')
plt.ylabel('Frequency')
plt.title('Transaction Amount Distribution')
plt.show()

# Define function for plotting proportions by variable
def PropByVar(df, variable):
    if variable in df.columns:
        dataframe_pie = df[variable].value_counts()
        ax = dataframe_pie.plot.pie(figsize=(8, 8), autopct='%1.2f%%', fontsize=12)
        ax.set_title(variable + ' \n', fontsize=15)
        return np.round(dataframe_pie / df.shape[0] * 100, 2)
    else:
        print(f"Column {variable} not found.")
        return None

PropByVar(df, 'isHighRiskCountry')
PropByVar(df, 'isFradulent')

# Heatmap of correlations
fig, ax = plt.subplots(figsize=(15, 7))
s.heatmap(df.corr(), ax=ax, annot=True)
plt.show()

# Boxplot of AverageAmountTransactionDay
plt.boxplot(df['AverageAmountTransactionDay'])
plt.title('Boxplot of Average Amount Transaction Day')
plt.show()

# Use Seaborn boxplot for better visualization
s.boxplot(df['AverageAmountTransactionDay'], color='m')
plt.title('Seaborn Boxplot of Average Amount Transaction Day')
plt.show()

# List of variables to encode
var_mod = [
    'AverageAmountTransactionDay', 'TransactionAmount', 'Is_declined',
    'TotalNumberOfDeclinesDay', 'isForeignTransaction', 'isHighRiskCountry',
    'DailyChargebackAvgAmt', '6_MonthAvgChbkAmt', '6_MonthChbkFreq',
    'isFradulent'
]

# Label encoding
le = LabelEncoder()
for i in var_mod:
    if i in df.columns:
        df[i] = le.fit_transform(df[i]).astype(int)

# Scatter plot between AverageAmountTransactionDay and DailyChargebackAvgAmt
fig, ax = plt.subplots(figsize=(16, 8))
ax.scatter(df['AverageAmountTransactionDay'], df['DailyChargebackAvgAmt'])
ax.set_xlabel('AverageAmountTransactionDay')
ax.set_ylabel('DailyChargebackAvgAmt')
ax.set_title('Daily Transaction & Chargeback Amount')
plt.show()

# Line plot of TransactionAmount vs DailyChargebackAvgAmt
plt.plot(df["TransactionAmount"], df["DailyChargebackAvgAmt"], color='g')
plt.xlabel('TransactionAmount')
plt.ylabel('DailyChargebackAvgAmt')
plt.title('Credit Card Transaction')
plt.show()

# Prepare the dataset for training
X = df.drop(labels='isFradulent', axis=1)
y = df.loc[:, 'isFradulent']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=1, stratify=y)

print("Number of training dataset: ", len(X_train))
print("Number of test dataset: ", len(X_test))
print("Total number of dataset: ", len(X_train) + len(X_test))

# Define function for bar plot of categorical features vs target
def qul_No_qul_bar_plot(df, bygroup):
    if bygroup in df.columns:
        dataframe_by_Group = p.crosstab(df[bygroup], columns=df["isFradulent"], normalize='index')
        dataframe_by_Group = np.round((dataframe_by_Group * 100), decimals=2)
        ax = dataframe_by_Group.plot.bar(figsize=(15, 7))
        vals = ax.get_yticks()
        ax.set_yticklabels(['{:3.0f}%'.format(x) for x in vals])
        ax.set_xticklabels(dataframe_by_Group.index, rotation=0, fontsize=15)
        ax.set_title(f'Credit Card Transaction (%) (by {dataframe_by_Group.index.name})\n', fontsize=15)
        ax.set_xlabel(dataframe_by_Group.index.name, fontsize=12)
        ax.set_ylabel('(%)', fontsize=12)
        ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=12)
        rects = ax.patches
        for rect in rects:
            height = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, height + 2, str(height) + '%', ha='center', va='bottom', fontsize=12)
        return dataframe_by_Group
    else:
        print(f"Column {bygroup} not found.")
        return None

# Call the function for a specific variable
qul_No_qul_bar_plot(df, 'TotalNumberOfDeclinesDay')