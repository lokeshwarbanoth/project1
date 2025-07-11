# Import necessary packages
import pandas as pd  # Use 'pd' for pandas
import matplotlib.pyplot as plt
import seaborn as sns  # Use 'sns' for seaborn
import numpy as np  # Use 'np' for numpy
import warnings
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# Ignore warnings
warnings.filterwarnings('ignore')

# Load and clean dataset
data = pd.read_csv('creditcard.csv')
data.drop(['TransactionDate', 'Merchant_id'], axis=1, inplace=True)  # Drop unnecessary columns
df = data.dropna()  # Drop rows with missing values

# Label encoding for categorical variables
var_mod = ['Is_declined', 'isForeignTransaction', 'isHighRiskCountry', 'isFradulent']
le = LabelEncoder()
for var in var_mod:
    df[var] = le.fit_transform(df[var]).astype(int)

# Split features and target variable
X = df.drop(labels='isFradulent', axis=1)
y = df['isFradulent']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=1, stratify=y)

# Display dataset information
print("Number of training dataset: ", len(X_train))
print("Number of test dataset: ", len(X_test))
print("Total number of dataset: ", len(X_train) + len(X_test))

# Logistic Regression Model
logR = LogisticRegression(max_iter=1000)  # Ensure enough iterations for convergence
logR.fit(X_train, y_train)
predictLR = logR.predict(X_test)

# Classification report for Logistic Regression
print("\nClassification report of Logistic Regression Results:\n")
print(classification_report(y_test, predictLR))

# Confusion Matrix for Logistic Regression
cm1 = confusion_matrix(y_test, predictLR)
print('Confusion Matrix result of Logistic Regression is:\n', cm1)

# Calculate Sensitivity and Specificity
sensitivity = cm1[0, 0] / (cm1[0, 0] + cm1[0, 1])
print('\nSensitivity:', sensitivity)

specificity = cm1[1, 1] / (cm1[1, 0] + cm1[1, 1])
print('Specificity:', specificity)

# Cross-validation for accuracy
accuracy = cross_val_score(logR, X, y, scoring='accuracy', cv=2)  # Using 2 splits due to small dataset
print('\nCross validation test results of accuracy:')
print(accuracy)
LR = accuracy.mean() * 100
print("\nAccuracy result of Logistic Regression is:", LR)

# Accuracy bar chart function
def graph():
    data = [LR]
    alg = "Logistic Regression"
    plt.figure(figsize=(5, 5))
    b = plt.bar(alg, data, color=("c"))
    plt.title("Accuracy comparison of Credit Card Fraud", fontsize=15)
    plt.legend([b], [data], fontsize=9)
    plt.show()

# Plotting the accuracy bar chart
graph()

# Calculate confusion matrix stats
TP = cm1[0, 0]
FP = cm1[1, 0]
FN = cm1[1, 1]
TN = cm1[0, 1]

print("\nTrue Positive:", TP)
print("True Negative:", TN)
print("False Positive:", FP)
print("False Negative:", FN)

# Calculate performance metrics
TPR = TP / (TP + FN)  # True Positive Rate
TNR = TN / (TN + FP)  # True Negative Rate
FPR = FP / (FP + TN)  # False Positive Rate
FNR = FN / (TP + FN)  # False Negative Rate

print("\nTrue Positive Rate:", TPR)
print("True Negative Rate:", TNR)
print("False Positive Rate:", FPR)
print("False Negative Rate:", FNR)

PPV = TP / (TP + FP)  # Positive Predictive Value
NPV = TN / (TN + FN)  # Negative Predictive Value

print("\nPositive Predictive Value:", PPV)
print("Negative Predictive Value:", NPV)

# Plot confusion matrix function
def plot_confusion_matrix(cm, title='Confusion Matrix - Logistic Regression', cmap=plt.cm.Blues):
    target_names = ['Not Fraudulent', 'Fraudulent']
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(target_names))
    plt.xticks(tick_marks, target_names, rotation=45)
    plt.yticks(tick_marks, target_names)
    plt.tight_layout()
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

# Print and plot confusion matrix
print("\nConfusion matrix - Logistic Regression:")
print(cm1)
plot_confusion_matrix(cm1)