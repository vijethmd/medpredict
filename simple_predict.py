# simple_predict.py
import sys
import json
import pickle

def predict_symptoms(symptoms_text):
    try:
        # Load the model
        with open('disease_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        vectorizer = model_data['vectorizer']
        model = model_data['model']
        disease_mapping = model_data['disease_mapping']
        
        # Clean text
        def clean_text(text):
            import re
            text = str(text).lower()
            text = re.sub(r'[^\w\s]', '', text)
            return text.strip()
        
        # Predict
        cleaned_text = clean_text(symptoms_text)
        X = vectorizer.transform([cleaned_text])
        
        prediction_idx = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0]
        
        predicted_disease = disease_mapping[prediction_idx]
        confidence = probabilities[prediction_idx]
        
        # Get top predictions
        top_3_indices = probabilities.argsort()[-3:][::-1]
        top_predictions = []
        
        for idx in top_3_indices:
            if probabilities[idx] > 0.1:
                top_predictions.append({
                    'disease': disease_mapping[idx],
                    'confidence': float(probabilities[idx])
                })
        
        return {
            'primary_prediction': predicted_disease,
            'confidence': float(confidence),
            'top_predictions': top_predictions
        }
        
    except Exception as e:
        # Fallback prediction
        symptoms = symptoms_text.lower()
        if 'headache' in symptoms and 'fever' in symptoms:
            return {
                'primary_prediction': 'Common Cold',
                'confidence': 0.7,
                'top_predictions': [{'disease': 'Common Cold', 'confidence': 0.7}]
            }
        else:
            return {
                'primary_prediction': 'Consult Doctor',
                'confidence': 0.5,
                'top_predictions': [{'disease': 'Consult Doctor', 'confidence': 0.5}]
            }

if __name__ == "__main__":
    if len(sys.argv) > 1:
        symptoms_text = sys.argv[1]
        result = predict_symptoms(symptoms_text)
        print(json.dumps(result))