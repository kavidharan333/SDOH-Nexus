"""
SDOH Risk Prediction API Server
Backend Flask application for serving ML model predictions
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os
from pathlib import Path
import logging

# ============================================================
# CONFIGURATION
# ============================================================

app = Flask(__name__)
CORS(app)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================
# MODEL LOADING
# ============================================================

MODEL_PATH = os.getenv('MODEL_PATH', r'D:\SDOH\Modeling\scripts\sdoh_catboost_pipeline.pkl')

# Global model bundle
model_bundle = None
model = None
features = None
categorical_cols = None

def load_model():
    """Load the trained model bundle"""
    global model_bundle, model, features, categorical_cols
    
    try:
        if not os.path.exists(MODEL_PATH):
            logger.warning(f"Model file not found at {MODEL_PATH}")
            return False
        
        model_bundle = joblib.load(MODEL_PATH)
        model = model_bundle['model']
        features = model_bundle['features']
        categorical_cols = model_bundle.get('categorical', [])
        
        logger.info(f"Model loaded successfully. Features: {len(features)}")
        logger.info(f"Categorical columns: {len(categorical_cols)}")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        return False

def risk_category(prob):
    """Categorize risk based on probability"""
    if prob >= 0.70:
        return 'High'
    elif prob >= 0.40:
        return 'Medium'
    else:
        return 'Low'

# ============================================================
# ENDPOINTS
# ============================================================

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    }), 200

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict risk for a single patient
    
    Expected JSON:
    {
        "patient_data": {
            "feature1": value1,
            "feature2": value2,
            ...
        }
    }
    """
    try:
        if model is None:
            return jsonify({
                'error': 'Model not loaded'
            }), 503
        
        data = request.get_json()
        
        if not data or 'patient_data' not in data:
            return jsonify({
                'error': 'Missing patient_data in request'
            }), 400
        
        patient_data = data['patient_data']
        
        # Create DataFrame with the required features
        df = pd.DataFrame([patient_data])
        
        # Ensure we have all required features
        for feature in features:
            if feature not in df.columns:
                df[feature] = 0
        
        # Select only the required features
        X = df[features].copy()
        
        # Convert categorical columns to string
        for col in categorical_cols:
            if col in X.columns:
                X[col] = X[col].astype(str)
        
        # Get prediction
        risk_probability = model.predict_proba(X)[0][1]
        risk_cat = risk_category(risk_probability)
        
        return jsonify({
            'success': True,
            'risk_probability': float(risk_probability),
            'risk_category': risk_cat,
            'patient_id': patient_data.get('patient_id', 'unknown')
        }), 200
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({
            'error': f'Prediction failed: {str(e)}'
        }), 500

@app.route('/api/predict-batch', methods=['POST'])
def predict_batch():
    """
    Predict risk for multiple patients
    
    Expected JSON:
    {
        "patients": [
            {"patient_id": "P001", "feature1": value1, ...},
            {"patient_id": "P002", "feature1": value1, ...},
            ...
        ]
    }
    """
    try:
        if model is None:
            return jsonify({
                'error': 'Model not loaded'
            }), 503
        
        data = request.get_json()
        
        if not data or 'patients' not in data:
            return jsonify({
                'error': 'Missing patients in request'
            }), 400
        
        patients = data['patients']
        
        # Create DataFrame
        df = pd.DataFrame(patients)
        
        # Ensure we have all required features
        for feature in features:
            if feature not in df.columns:
                df[feature] = 0
        
        # Select only the required features
        X = df[features].copy()
        
        # Convert categorical columns to string
        for col in categorical_cols:
            if col in X.columns:
                X[col] = X[col].astype(str)
        
        # Get predictions
        risk_probabilities = model.predict_proba(X)[:, 1]
        
        # Build results
        results = []
        for i, prob in enumerate(risk_probabilities):
            results.append({
                'patient_id': patients[i].get('patient_id', f'patient_{i}'),
                'risk_probability': float(prob),
                'risk_category': risk_category(prob)
            })
        
        return jsonify({
            'success': True,
            'predictions': results,
            'total': len(results)
        }), 200
    
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({
            'error': f'Batch prediction failed: {str(e)}'
        }), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    if model is None:
        return jsonify({
            'error': 'Model not loaded'
        }), 503
    
    return jsonify({
        'model_loaded': True,
        'num_features': len(features),
        'features': features,
        'categorical_features': categorical_cols,
        'risk_thresholds': {
            'high': 0.70,
            'medium': 0.40,
            'low': 0.0
        }
    }), 200

# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def server_error(error):
    return jsonify({'error': 'Internal server error'}), 500

# ============================================================
# APP INITIALIZATION
# ============================================================

@app.before_request
def before_request():
    """Load model on first request if not already loaded"""
    global model
    if model is None:
        load_model()

if __name__ == '__main__':
    # Load model on startup
    if load_model():
        logger.info("Model loaded successfully. Starting server...")
    else:
        logger.warning("Model not found. Running in demo mode...")
    
    # Run the app
    app.run(
        host='127.0.0.1',
        port=5000,
        debug=True
    )
