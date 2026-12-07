
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import warnings

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

warnings.filterwarnings('ignore')

data = pd.read_csv('creditcard.csv')

data.drop(['Merchant_id', 'TransactionDate'], axis=1, inplace=True)

df = data.dropna()

print("Columns in the dataset:", df.columns)

var_mod = ['Is_declined', 'isForeignTransaction', 'isHighRiskCountry', 'isFradulent']

le = LabelEncoder()

for i in var_mod:
    df[i] = le.fit_transform(df[i]).astype(int)

X = df.drop(labels='isFradulent', axis=1)
y = df['isFradulent']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=1, stratify=y
)

print("Number of training dataset:", len(X_train))
print("Number of test dataset:", len(X_test))
print("Total number of dataset:", len(X_train) + len(X_test))

rfc = RandomForestClassifier(random_state=1)

rfc.fit(X_train, y_train)

predictRF = rfc.predict(X_test)

print("\nClassification report of Random Forest Results:\n")
print(classification_report(y_test, predictRF))

cm1 = confusion_matrix(y_test, predictRF)

print('Confusion Matrix result of Random Forest Classifier is:\n', cm1)

TN, FP, FN, TP = cm1.ravel()

sensitivity1 = TP / (TP + FN)
specificity1 = TN / (TN + FP)

print('\nSensitivity:', sensitivity1)
print('Specificity:', specificity1)

accuracy = cross_val_score(rfc, X, y, scoring='accuracy', cv=2)

print('\nCross validation test results of accuracy:')
print(accuracy)

RF = accuracy.mean() * 100

print("\nAccuracy result of Random Forest Classifier is:", RF)

def graph():
    data = [RF]
    alg = "Random Forest Classifier"

    plt.figure(figsize=(5, 5))
    b = plt.bar(alg, data, color="r")

    plt.title("Accuracy comparison of Credit Card Fraud", fontsize=15)
    plt.legend(b, [f'{d:.2f}%' for d in data], fontsize=9)

    plt.show()

graph()

print("\nTrue Positive:", TP)
print("True Negative:", TN)
print("False Positive:", FP)
print("False Negative:", FN)

TPR = TP / (TP + FN)
TNR = TN / (TN + FP)
FPR = FP / (FP + TN)
FNR = FN / (TP + FN)

print("\nTrue Positive Rate:", TPR)
print("True Negative Rate:", TNR)
print("False Positive Rate:", FPR)
print("False Negative Rate:", FNR)

PPV = TP / (TP + FP)
NPV = TN / (TN + FN)

print("\nPositive Predictive Value:", PPV)
print("Negative Predictive Value:", NPV)

def plot_confusion_matrix(cm1, title='Confusion matrix - Random Forest Classifier', cmap=plt.cm.Blues):
    target_names = ['Not Fraud', 'Fraud']

    plt.imshow(cm1, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()

    tick_marks = np.arange(len(target_names))

    plt.xticks(tick_marks, target_names, rotation=45)
    plt.yticks(tick_marks, target_names)

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

    plt.show()

print('\nConfusion matrix - Random Forest Classifier:')
plot_confusion_matrix(cm1)
