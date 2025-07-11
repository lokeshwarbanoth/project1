import numpy as np
from flask import Flask, request, jsonify, render_template
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load('lr.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    '''For rendering results on HTML GUI'''
    # Extract input features from form
    int_features = [float(x) for x in request.form.values()]
    final_features = [np.array(int_features)]
    
    # Debug print to check input
    print("Final input features:", final_features)
    
    # Make prediction
    prediction = model.predict(final_features)
    output = 'Fraudulent' if prediction[0] == 1 else 'Not Fraudulent'
    
    return render_template('index.html', prediction_text='This Transaction is {}'.format(output))

if __name__ == "__main__":
    app.run(host="localhost", port=5000, debug=True)