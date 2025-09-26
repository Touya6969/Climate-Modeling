from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime

app = Flask(__name__)

# Load trained models and preprocessing objects
MODEL_DIR = '../models'
try:
    # Try to load engagement prediction model first
    try:
        model = joblib.load(os.path.join(MODEL_DIR, 'best_engagement_model.pkl'))
        scaler = joblib.load(os.path.join(MODEL_DIR, 'engagement_scaler.pkl'))
        with open(os.path.join(MODEL_DIR, 'engagement_model_metadata.json'), 'r') as f:
            metadata = json.load(f)
        label_encoders = {}
        print("Engagement prediction model loaded!")
    except FileNotFoundError:
        # Fallback to climate model
        model = joblib.load(os.path.join(MODEL_DIR, 'best_climate_model.pkl'))
        scaler = joblib.load(os.path.join(MODEL_DIR, 'feature_scaler.pkl'))
        label_encoders = joblib.load(os.path.join(MODEL_DIR, 'label_encoders.pkl'))
        with open(os.path.join(MODEL_DIR, 'model_metadata.json'), 'r') as f:
            metadata = json.load(f)
        print("Climate model loaded!")
    
    MODEL_LOADED = True
    print("Models loaded successfully!")
except Exception as e:
    print(f"Error loading models: {e}")
    MODEL_LOADED = False
    model = None
    scaler = None
    label_encoders = {}
    metadata = {}

@app.route('/')
def home():
    """Home page with input form"""
    return render_template('index.html', 
                         model_loaded=MODEL_LOADED,
                         model_info=metadata)

@app.route('/predict', methods=['POST'])
def predict():
    """Make prediction based on user input"""
    if not MODEL_LOADED:
        return jsonify({'error': 'Model not loaded properly'})
    
    try:
        # Get input data from form
        data = request.json
        
        # Create input dataframe
        input_data = {}
        
        # Handle numerical features
        numerical_features = ['Year', 'Month', 'Temperature_Anomaly', 'Latitude', 'Longitude']
        for feature in numerical_features:
            if feature in data:
                input_data[feature] = float(data[feature])
        
        # Handle categorical features
        categorical_features = ['Region', 'Station_Type']
        for feature in categorical_features:
            if feature in data and feature in label_encoders:
                # Encode categorical variable
                try:
                    encoded_value = label_encoders[feature].transform([data[feature]])[0]
                    input_data[f'{feature}_encoded'] = encoded_value
                except ValueError:
                    # If unseen category, use mode
                    input_data[f'{feature}_encoded'] = 0
        
        # Create DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Ensure all required features are present
        required_features = metadata.get('feature_columns', [])
        for feature in required_features:
            if feature not in input_df.columns:
                # Use default values for missing features
                if feature.endswith('_encoded'):
                    input_df[feature] = 0
                else:
                    input_df[feature] = 0.0
        
        # Reorder columns to match training
        input_df = input_df[required_features]
        
        # Apply scaling if needed
        if metadata.get('best_model_name') == 'Linear Regression':
            input_scaled = scaler.transform(input_df)
            prediction = model.predict(input_scaled)[0]
        else:
            prediction = model.predict(input_df)[0]
        
        # Prepare response
        response = {
            'prediction': round(float(prediction), 2),
            'target_variable': metadata.get('target_column', 'Climate Indicator'),
            'model_used': metadata.get('best_model_name', 'Unknown'),
            'prediction_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'input_features': input_data
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'})

@app.route('/model_info')
def model_info():
    """Return model information"""
    if not MODEL_LOADED:
        return jsonify({'error': 'Model not loaded'})
    
    return jsonify(metadata)

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': MODEL_LOADED,
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
