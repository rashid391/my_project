import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_diabetes
import pickle
import os

app = Flask(__name__)

# Global variables for model and scaler
model = None
scaler = None

def train_and_save_model():
    """Train and save the model"""
    global model, scaler
    
    # Load dataset
    diabetes = load_diabetes()
    df = pd.DataFrame(data=diabetes.data, columns=diabetes.feature_names)
    
    # Convert target to binary classification
    median_target = np.median(diabetes.target)
    df['target'] = (diabetes.target > median_target).astype(int)
    
    # Prepare data
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split and scale
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Save model and scaler
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    return model, scaler

def load_model():
    """Load trained model and scaler"""
    global model, scaler
    
    if os.path.exists('model.pkl') and os.path.exists('scaler.pkl'):
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
    else:
        model, scaler = train_and_save_model()
    
    return model, scaler

@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Make prediction based on user input"""
    try:
        # Get form data
        data = {
            'age': float(request.form['age']),
            'sex': float(request.form['sex']),
            'bmi': float(request.form['bmi']),
            'bp': float(request.form['bp']),
            's1': float(request.form['s1']),
            's2': float(request.form['s2']),
            's3': float(request.form['s3']),
            's4': float(request.form['s4']),
            's5': float(request.form['s5']),
            's6': float(request.form['s6'])
        }
        
        # Convert to DataFrame
        input_data = pd.DataFrame([data])
        
        # Scale the input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        # Interpret results
        result = {
            'prediction': 'Diabetes' if prediction == 1 else 'No Diabetes',
            'probability': float(max(probability)),
            'confidence': f"{max(probability)*100:.2f}%"
        }
        
        return render_template('result.html', result=result, data=data)
        
    except Exception as e:
        return render_template('error.html', error=str(e))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for prediction"""
    try:
        data = request.get_json()
        
        # Convert to DataFrame
        input_data = pd.DataFrame([data])
        
        # Scale the input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        result = {
            'prediction': int(prediction),
            'probability': float(max(probability)),
            'label': 'Diabetes' if prediction == 1 else 'No Diabetes'
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # Load or train model
    load_model()
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)
