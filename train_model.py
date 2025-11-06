# train_model.py
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle
import json

class DiseasePredictor:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.model = None
        self.symptom_mapping = {}
        self.disease_mapping = {}
        
    def load_data(self, file_path):
        """Load and preprocess the dataset"""
        df = pd.read_csv(file_path)
        print("Dataset columns:", df.columns.tolist())
        return df
    
    def preprocess_text(self, text):
        """Clean and preprocess symptom text"""
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
        text = re.sub(r'\d+', '', text)      # Remove numbers
        return text.strip()
    
    def prepare_training_data(self, df):
        """Prepare training data from the dataset"""
        symptoms_list = []
        diseases_list = []
        
        # Assuming the dataset has columns like Symptom_1, Symptom_2, ..., Symptom_17 and Disease
        for _, row in df.iterrows():
            symptoms = []
            for i in range(1, 18):  # Based on your dataset structure
                symptom_col = f'Symptom_{i}'
                if symptom_col in df.columns and pd.notna(row[symptom_col]):
                    symptom = self.preprocess_text(row[symptom_col])
                    if symptom:
                        symptoms.append(symptom)
            
            if symptoms and pd.notna(row['Disease']):
                symptoms_text = ' '.join(symptoms)
                symptoms_list.append(symptoms_text)
                diseases_list.append(row['Disease'])
        
        return symptoms_list, diseases_list
    
    def create_model(self, model_type='naive_bayes'):
        """Create and train the model"""
        if model_type == 'naive_bayes':
            self.model = MultinomialNB()
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif model_type == 'svm':
            self.model = SVC(kernel='linear', probability=True)
        else:
            raise ValueError("Unsupported model type")
    
    def train(self, file_path, model_type='naive_bayes'):
        """Train the disease prediction model"""
        print("Loading data...")
        df = self.load_data(file_path)
        
        print("Preparing training data...")
        symptoms, diseases = self.prepare_training_data(df)
        
        print(f"Training on {len(symptoms)} samples...")
        
        # Create disease mapping
        unique_diseases = list(set(diseases))
        self.disease_mapping = {i: disease for i, disease in enumerate(unique_diseases)}
        disease_to_index = {disease: i for i, disease in enumerate(unique_diseases)}
        
        # Convert diseases to numerical labels
        y = [disease_to_index[disease] for disease in diseases]
        
        # Vectorize symptoms
        X = self.vectorizer.fit_transform(symptoms)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Create and train model
        self.create_model(model_type)
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model trained with accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                  target_names=[self.disease_mapping[i] for i in range(len(unique_diseases))]))
        
        return accuracy
    
    def predict(self, symptoms_text):
        """Predict disease from symptoms text"""
        if self.model is None:
            raise Exception("Model not trained. Please train the model first.")
        
        # Preprocess input
        processed_text = self.preprocess_text(symptoms_text)
        
        # Vectorize
        X = self.vectorizer.transform([processed_text])
        
        # Predict
        prediction_idx = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0]
        
        predicted_disease = self.disease_mapping[prediction_idx]
        confidence = probability[prediction_idx]
        
        # Get top 3 predictions
        top_3_idx = probability.argsort()[-3:][::-1]
        top_3_diseases = [
            {
                'disease': self.disease_mapping[idx],
                'confidence': float(probability[idx])
            }
            for idx in top_3_idx
        ]
        
        return {
            'primary_prediction': predicted_disease,
            'confidence': float(confidence),
            'top_predictions': top_3_diseases
        }
    
    def save_model(self, model_path='models/disease_model.pkl'):
        """Save the trained model"""
        import os
        os.makedirs('models', exist_ok=True)
        
        model_data = {
            'vectorizer': self.vectorizer,
            'model': self.model,
            'disease_mapping': self.disease_mapping
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        # Save disease mapping as JSON for easy reading
        with open('models/disease_mapping.json', 'w') as f:
            json.dump(self.disease_mapping, f, indent=2)
        
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path='models/disease_model.pkl'):
        """Load a trained model"""
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.vectorizer = model_data['vectorizer']
        self.model = model_data['model']
        self.disease_mapping = model_data['disease_mapping']
        
        print("Model loaded successfully")

# Training script
if __name__ == "__main__":
    # Initialize predictor
    predictor = DiseasePredictor()
    
    # Train the model
    print("Training Disease Prediction Model...")
    accuracy = predictor.train('dataset.csv', model_type='naive_bayes')
    
    # Save the model
    predictor.save_model()
    
    # Test prediction
    test_symptoms = "headache fever cough running nose"
    result = predictor.predict(test_symptoms)
    print(f"\nTest Prediction: {result}")