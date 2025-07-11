import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

# Load a sample dataset (Iris dataset)
data = load_iris()
X = data.data
y = data.target

# Train a logistic regression model
model = LogisticRegression(max_iter=200)
model.fit(X, y)

# Save the model to a .pkl file
joblib.dump(model, 'lr.pkl')

print("Model saved as lr.pkl")