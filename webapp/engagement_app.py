from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from textblob import TextBlob

app = Flask(__name__)

# Load trained models and preprocessing objects
MODEL_DIR = '../models'
try:
    # Load engagement prediction model
    model = joblib.load(os.path.join(MODEL_DIR, 'best_engagement_model.pkl'))
    scaler = joblib.load(os.path.join(MODEL_DIR, 'engagement_scaler.pkl'))
    
    # Load model metadata
    with open(os.path.join(MODEL_DIR, 'engagement_model_metadata.json'), 'r') as f:
        metadata = json.load(f)
    
    MODEL_LOADED = True
    print("Engagement prediction model loaded successfully!")
except Exception as e:
    print(f"Error loading engagement model: {e}")
    MODEL_LOADED = False
    model = None
    scaler = None
    metadata = {}

@app.route('/')
def home():
    """Home page with engagement prediction form"""
    return render_template('engagement_index.html', 
                         model_loaded=MODEL_LOADED,
                         model_info=metadata)

@app.route('/predict_engagement', methods=['POST'])
def predict_engagement():
    """Predict social media engagement based on content characteristics"""
    if not MODEL_LOADED:
        return jsonify({'error': 'Model not loaded properly'})
    
    try:
        # Get input data from form
        data = request.json
        
        # Create input features based on text and metadata
        input_data = {}
        
        # Get text content and analyze it
        text_content = data.get('text', '')
        if text_content:
            # Text analysis features
            input_data['text_length'] = len(text_content)
            input_data['word_count'] = len(text_content.split())
            input_data['sentence_count'] = len([s for s in text_content.split('.') if s.strip()]) + 1
            
            # Sentiment analysis
            try:
                blob = TextBlob(text_content)
                input_data['sentiment_polarity'] = blob.sentiment.polarity
                input_data['sentiment_subjectivity'] = blob.sentiment.subjectivity
            except:
                input_data['sentiment_polarity'] = 0.0
                input_data['sentiment_subjectivity'] = 0.5
        else:
            # Default text features if no text provided
            input_data['text_length'] = 100
            input_data['word_count'] = 15
            input_data['sentence_count'] = 2
            input_data['sentiment_polarity'] = 0.0
            input_data['sentiment_subjectivity'] = 0.5
        
        # Temporal features
        input_data['hour'] = int(data.get('hour', datetime.now().hour))
        input_data['day_of_week'] = int(data.get('day_of_week', datetime.now().weekday()))
        input_data['month'] = int(data.get('month', datetime.now().month))
        input_data['year'] = int(data.get('year', datetime.now().year))
        
        # Create DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Ensure all required features are present
        required_features = metadata.get('feature_columns', [])
        for feature in required_features:
            if feature not in input_df.columns:
                # Use average values for missing features
                if feature == 'text_length':
                    input_df[feature] = 150
                elif feature == 'word_count':
                    input_df[feature] = 20
                elif feature == 'sentence_count':
                    input_df[feature] = 2
                elif feature == 'sentiment_polarity':
                    input_df[feature] = 0.1
                elif feature == 'sentiment_subjectivity':
                    input_df[feature] = 0.5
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
        
        # Ensure prediction is non-negative
        prediction = max(0, prediction)
        
        # Calculate engagement breakdown (rough estimates)
        estimated_likes = max(0, int(prediction * 0.7 + np.random.normal(0, 0.5)))
        estimated_comments = max(0, int(prediction * 0.3 + np.random.normal(0, 0.3)))
        
        # Prepare response
        response = {
            'total_engagement': round(float(prediction), 2),
            'estimated_likes': estimated_likes,
            'estimated_comments': estimated_comments,
            'engagement_category': get_engagement_category(prediction),
            'model_used': metadata.get('best_model_name', 'Unknown'),
            'prediction_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'input_analysis': {
                'text_length': input_data.get('text_length', 0),
                'word_count': input_data.get('word_count', 0),
                'sentiment_polarity': round(input_data.get('sentiment_polarity', 0), 3),
                'sentiment_category': get_sentiment_category(input_data.get('sentiment_polarity', 0)),
                'posting_hour': input_data.get('hour', 0)
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'})

def get_engagement_category(engagement_score):
    """Categorize engagement level"""
    if engagement_score < 2:
        return 'Low'
    elif engagement_score < 5:
        return 'Medium'
    elif engagement_score < 10:
        return 'High'
    else:
        return 'Very High'

def get_sentiment_category(polarity):
    """Categorize sentiment"""
    if polarity > 0.1:
        return 'Positive'
    elif polarity < -0.1:
        return 'Negative'
    else:
        return 'Neutral'

@app.route('/analyze_text', methods=['POST'])
def analyze_text():
    """Analyze text content for sentiment and characteristics"""
    try:
        data = request.json
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'})
        
        # Text analysis
        blob = TextBlob(text)
        
        analysis = {
            'text_length': len(text),
            'word_count': len(text.split()),
            'sentence_count': len([s for s in text.split('.') if s.strip()]) + 1,
            'sentiment_polarity': round(blob.sentiment.polarity, 3),
            'sentiment_subjectivity': round(blob.sentiment.subjectivity, 3),
            'sentiment_category': get_sentiment_category(blob.sentiment.polarity),
            'climate_keywords': count_climate_keywords(text)
        }
        
        return jsonify(analysis)
        
    except Exception as e:
        return jsonify({'error': f'Analysis error: {str(e)}'})

def count_climate_keywords(text):
    """Count climate-related keywords in text"""
    climate_keywords = [
        'climate', 'global warming', 'greenhouse', 'carbon', 'co2', 'emission',
        'temperature', 'weather', 'environment', 'renewable', 'fossil', 'pollution',
        'sustainability', 'green energy', 'solar', 'wind', 'ice', 'sea level'
    ]
    
    text_lower = text.lower()
    keyword_count = {}
    
    for keyword in climate_keywords:
        count = text_lower.count(keyword)
        if count > 0:
            keyword_count[keyword] = count
    
    return {
        'total_keywords': sum(keyword_count.values()),
        'unique_keywords': len(keyword_count),
        'keywords_found': keyword_count
    }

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
        'model_type': 'engagement_prediction',
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
