# Import necessary libraries
import pandas as pd  # Use 'pd' for pandas
import numpy as np  # Use 'np' for numpy
import matplotlib.pyplot as plt
import seaborn as sns  # Use 'sns' for seaborn
import warnings

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# Ignore warnings
warnings.filterwarnings('ignore')

# Load and clean dataset
data = pd.read_csv('creditcard.csv')
data.drop(['Merchant_id', 'TransactionDate'], axis=1, inplace=True)  # Drop unnecessary columns
df = data.dropna()  # Drop rows with missing values

# Encode categorical variables
var_mod = ['Is_declined', 'isForeignTransaction', 'isHighRiskCountry', 'isFradulent']
le = LabelEncoder()
for var in var_mod:
    df[var] = le.fit_transform(df[var]).astype(int)

# Split features and target variable
X = df.drop(labels='isFradulent', axis=1)
y = df['isFradulent']

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=1, stratify=y)
print("Number of training dataset:", len(X_train))
print("Number of test dataset:", len(X_test))
print("Total number of dataset:", len(X_train) + len(X_test))

# Train Decision Tree Classifier
dtree = DecisionTreeClassifier()
dtree.fit(X_train, y_train)
predictDT = dtree.predict(X_test)

# Evaluation: Classification report
print("\nClassification report of Decision Tree Results:\n")
print(classification_report(y_test, predictDT))

# Confusion Matrix for Decision Tree
cm1 = confusion_matrix(y_test, predictDT)
print('Confusion Matrix result of Decision Tree Classifier is:\n', cm1)

# Sensitivity and Specificity calculation
sensitivity = cm1[0, 0] / (cm1[0, 0] + cm1[0, 1])
specificity = cm1[1, 1] / (cm1[1, 0] + cm1[1, 1])
print('\nSensitivity:', sensitivity)
print('Specificity:', specificity)

# Cross-validation for accuracy (only if dataset is large enough for 5-fold)
if len(X) > 5:
    accuracy = cross_val_score(dtree, X, y, scoring='accuracy', cv=5)  # Use 5-fold cross-validation for better results
    print('\nCross-validation accuracy results:')
    print(accuracy)
    DT = accuracy.mean() * 100
    print("\nAccuracy result of Decision Tree Classifier is:", DT)
else:
    print("\nDataset is too small for 5-fold cross-validation. Using accuracy from test set.")
    DT = accuracy_score(y_test, predictDT) * 100
    print("\nAccuracy result on test set:", DT)

# Accuracy bar chart function
def graph():
    data = [DT]
    alg = "Decision Tree Classification"
    plt.figure(figsize=(5, 5))
    b = plt.bar(alg, data, color="pink")
    plt.title("Accuracy Comparison of Credit Card Fraud", fontsize=15)
    plt.legend([b], [data], fontsize=9)
    plt.show()

# Plotting the accuracy bar chart
graph()

# Confusion matrix metrics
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

# Plot confusion matrix
def plot_confusion_matrix(cm, title='Confusion Matrix - Decision Tree Classifier', cmap=plt.cm.Blues):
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
print('\nConfusion Matrix - Decision Tree Classifier:')
print(cm1)
plot_confusion_matrix(cm1)