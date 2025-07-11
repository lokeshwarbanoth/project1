# Import necessary libraries
import pandas as pd  # Use 'pd' for pandas
import numpy as np  # Use 'np' for numpy
import matplotlib.pyplot as plt
import seaborn as sns  # Use 'sns' for seaborn
import warnings

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# Ignore warnings
warnings.filterwarnings('ignore')

# Load and clean dataset
data = pd.read_csv('creditcard.csv')
data.drop(['TransactionDate', 'Merchant_id'], axis=1, inplace=True)  # Drop unnecessary columns
df = data.dropna()  # Drop rows with missing values

# Encode categorical variables
var_mod = ['Is_declined', 'isForeignTransaction', 'isHighRiskCountry', 'isFradulent']
le = LabelEncoder()
for i in var_mod:
    df[i] = le.fit_transform(df[i]).astype(int)

# Split features and target
X = df.drop(labels='isFradulent', axis=1)
y = df['isFradulent']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=1, stratify=y)
print("Number of training dataset:", len(X_train))
print("Number of test dataset:", len(X_test))
print("Total number of dataset:", len(X_train) + len(X_test))

# Train Naive Bayes classifier
gnb = GaussianNB()
gnb.fit(X_train, y_train)
predictNB = gnb.predict(X_test)

# Evaluation
print("\nClassification report of Naive Bayes Results:\n")
print(classification_report(y_test, predictNB))

# Confusion matrix result
cm = confusion_matrix(y_test, predictNB)
print('\nConfusion Matrix result of Naive Bayes:\n', cm)

# Sensitivity and Specificity
sensitivity = cm[0, 0] / (cm[0, 0] + cm[0, 1])
specificity = cm[1, 1] / (cm[1, 0] + cm[1, 1])
print('\nSensitivity:', sensitivity)
print('Specificity:', specificity)

# Cross-validation accuracy (adjusted for small datasets, cv=2 for now)
accuracy = cross_val_score(gnb, X, y, scoring='accuracy', cv=2)  # Adjusted to 2 folds for small datasets
print('\nCross-validation accuracy results:')
print(accuracy)
NB_accuracy = accuracy.mean() * 100
print("\nAverage accuracy from Cross-validation:", NB_accuracy)

# Accuracy bar chart
def plot_accuracy():
    data = [NB_accuracy]
    alg = "Naive Bayes"
    plt.figure(figsize=(5, 5))
    b = plt.bar(alg, data, color="yellow")
    plt.title("Accuracy Comparison of Credit Card Fraud Detection", fontsize=15)
    plt.legend([b], [data], fontsize=9)
    plt.show()

plot_accuracy()

# Confusion matrix metrics
TP = cm[0][0]
FP = cm[1][0]
FN = cm[1][1]
TN = cm[0][1]

print("\nTrue Positive:", TP)
print("True Negative:", TN)
print("False Positive:", FP)
print("False Negative:", FN)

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
def plot_confusion_matrix(cm, title='Confusion Matrix - Naive Bayes', cmap=plt.cm.Blues):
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

# Plot confusion matrix
print('\nConfusion matrix - Naive Bayes:')
print(cm)
plot_confusion_matrix(cm)