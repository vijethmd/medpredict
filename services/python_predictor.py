# services/python_predictor.py
import sys
import json
import pickle
import os

def load_model():
    """Load the trained model"""
    try:
        model_path = 'models/disease_model.pkl'
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        return None

def predict_disease(symptoms_text):
    """Predict disease from symptoms text"""
    model_data = load_model()
    if not model_data:
        return None
    
    vectorizer = model_data['vectorizer']
    model = model_data['model']
    disease_mapping = model_data['disease_mapping']
    
    # Preprocess
    def preprocess_text(text):
        import re
        text = str(text).lower()
        text = re.sub(r'[^\w\s]', '', text)
        text = re.sub(r'\d+', '', text)
        return text.strip()
    
    processed_text = preprocess_text(symptoms_text)
    X = vectorizer.transform([processed_text])
    
    # Predict
    prediction_idx = model.predict(X)[0]
    probability = model.predict_proba(X)[0]
    
    predicted_disease = disease_mapping[prediction_idx]
    confidence = probability[prediction_idx]
    
    # Get top predictions
    top_3_idx = probability.argsort()[-3:][::-1]
    top_3_diseases = [
        {
            'disease': disease_mapping[idx],
            'confidence': float(probability[idx])
        }
        for idx in top_3_idx
    ]
    
    return {
        'primary_prediction': predicted_disease,
        'confidence': float(confidence),
        'top_predictions': top_3_diseases
    }

if __name__ == "__main__":
    if len(sys.argv) > 1:
        symptoms_text = sys.argv[1]
        result = predict_disease(symptoms_text)
        if result:
            print(json.dumps(result))
        else:
            # Return fallback result
            fallback = {
                'primary_prediction': 'Consult Doctor',
                'confidence': 0.5,
                'top_predictions': [
                    {'disease': 'Consult Doctor', 'confidence': 0.5}
                ]
            }
            print(json.dumps(fallback))