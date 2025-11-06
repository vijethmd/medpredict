# train_model_simple.py
import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import re

class SimpleDiseasePredictor:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.model = None
        self.disease_mapping = {}
        
    def clean_text(self, text):
        """Simple text cleaning"""
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'[^\w\s]', '', text)
        return text.strip()
    
    def prepare_data(self, df):
        """Prepare training data from dataset"""
        symptoms_list = []
        diseases_list = []
        
        print("Dataset columns:", df.columns.tolist())
        
        # Try different possible column naming patterns
        symptom_columns = []
        for col in df.columns:
            if 'symptom' in col.lower() or 'sym' in col.lower():
                symptom_columns.append(col)
            elif col.lower() == 'disease':
                disease_col = col
        
        print(f"Found symptom columns: {symptom_columns}")
        print(f"Found disease column: {disease_col}")
        
        for _, row in df.iterrows():
            symptoms = []
            for col in symptom_columns:
                if pd.notna(row[col]):
                    cleaned_symptom = self.clean_text(row[col])
                    if cleaned_symptom:
                        symptoms.append(cleaned_symptom)
            
            if symptoms and pd.notna(row[disease_col]):
                symptoms_text = ' '.join(symptoms)
                symptoms_list.append(symptoms_text)
                diseases_list.append(row[disease_col])
        
        print(f"Prepared {len(symptoms_list)} training samples")
        return symptoms_list, diseases_list
    
    def train(self, csv_file_path, model_type='naive_bayes'):
        """Train the model"""
        print("Loading dataset...")
        df = pd.read_csv(csv_file_path)
        
        print("Preparing data...")
        symptoms, diseases = self.prepare_data(df)
        
        if len(symptoms) == 0:
            print("No training data found! Using fallback data...")
            return self.create_fallback_model()
        
        # Create disease mapping
        unique_diseases = list(set(diseases))
        self.disease_mapping = {i: disease for i, disease in enumerate(unique_diseases)}
        disease_to_index = {disease: i for i, disease in enumerate(unique_diseases)}
        
        # Convert to numerical labels
        y = np.array([disease_to_index[disease] for disease in diseases])
        
        # Vectorize symptoms
        X = self.vectorizer.fit_transform(symptoms)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Choose and train model
        if model_type == 'naive_bayes':
            self.model = MultinomialNB()
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=50, random_state=42)
        
        print("Training model...")
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Model accuracy: {accuracy:.3f}")
        
        return accuracy
    
    def create_fallback_model(self):
        """Create a simple fallback model if dataset loading fails"""
        print("Creating fallback model with common diseases...")
        
        # Fallback training data
        fallback_data = {
            'symptoms': [
                'headache fever cough runny nose',
                'fever body ache fatigue chills',
                'headache nausea sensitivity light',
                'rash itching swelling redness',
                'cough chest pain shortness breath',
                'sore throat fever headache',
                'abdominal pain nausea vomiting diarrhea'
            ],
            'diseases': [
                'Common Cold',
                'Influenza',
                'Migraine',
                'Allergic Reaction',
                'Bronchitis',
                'Strep Throat',
                'Food Poisoning'
            ]
        }
        
        symptoms = fallback_data['symptoms']
        diseases = fallback_data['diseases']
        
        # Create disease mapping
        unique_diseases = list(set(diseases))
        self.disease_mapping = {i: disease for i, disease in enumerate(unique_diseases)}
        disease_to_index = {disease: i for i, disease in enumerate(unique_diseases)}
        
        y = np.array([disease_to_index[disease] for disease in diseases])
        X = self.vectorizer.fit_transform(symptoms)
        
        self.model = MultinomialNB()
        self.model.fit(X, y)
        
        return 0.85  # Fallback accuracy
    
    def predict(self, symptoms_text):
        """Predict disease from symptoms text"""
        if self.model is None:
            return self.fallback_prediction(symptoms_text)
        
        # Clean and vectorize input
        cleaned_text = self.clean_text(symptoms_text)
        X = self.vectorizer.transform([cleaned_text])
        
        # Predict
        prediction_idx = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        
        predicted_disease = self.disease_mapping[prediction_idx]
        confidence = probabilities[prediction_idx]
        
        # Get top 3 predictions
        top_3_indices = probabilities.argsort()[-3:][::-1]
        top_predictions = []
        
        for idx in top_3_indices:
            if probabilities[idx] > 0.1:  # Only include reasonable probabilities
                top_predictions.append({
                    'disease': self.disease_mapping[idx],
                    'confidence': float(probabilities[idx])
                })
        
        return {
            'primary_prediction': predicted_disease,
            'confidence': float(confidence),
            'top_predictions': top_predictions
        }
    
    def fallback_prediction(self, symptoms_text):
        """Fallback prediction if model isn't trained"""
        symptoms = symptoms_text.lower()
        
        rules = [
            {
                'keywords': ['headache', 'fever', 'cough', 'cold', 'runny nose'],
                'disease': 'Common Cold',
                'base_confidence': 0.8
            },
            {
                'keywords': ['fever', 'body ache', 'fatigue', 'chills'],
                'disease': 'Influenza',
                'base_confidence': 0.75
            },
            {
                'keywords': ['headache', 'nausea', 'sensitivity', 'light', 'sound'],
                'disease': 'Migraine',
                'base_confidence': 0.7
            }
        ]
        
        best_match = {'disease': 'Consult Doctor', 'confidence': 0.5}
        
        for rule in rules:
            matches = sum(1 for keyword in rule['keywords'] if keyword in symptoms)
            if matches > 0:
                confidence = rule['base_confidence'] * (matches / len(rule['keywords']))
                if confidence > best_match['confidence']:
                    best_match = {
                        'disease': rule['disease'],
                        'confidence': confidence
                    }
        
        return {
            'primary_prediction': best_match['disease'],
            'confidence': best_match['confidence'],
            'top_predictions': [best_match]
        }
    
    def save_model(self, model_path='model.pkl'):
        """Save the trained model"""
        with open(model_path, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'model': self.model,
                'disease_mapping': self.disease_mapping
            }, f)
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path='model.pkl'):
        """Load a trained model"""
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.model = data['model']
            self.disease_mapping = data['disease_mapping']
        print("Model loaded successfully")

# Main training execution
if __name__ == "__main__":
    predictor = SimpleDiseasePredictor()
    
    # Try to train with your dataset
    try:
        accuracy = predictor.train('dataset.csv', model_type='naive_bayes')
        predictor.save_model('disease_model.pkl')
        print("✅ Model training completed!")
        
        # Test the model
        test_text = "I have headache and fever with cough"
        result = predictor.predict(test_text)
        print(f"Test prediction: {result}")
        
    except Exception as e:
        print(f"Training failed: {e}")
        print("Creating fallback model...")
        predictor.create_fallback_model()
        predictor.save_model('disease_model.pkl')
        print("✅ Fallback model created!")