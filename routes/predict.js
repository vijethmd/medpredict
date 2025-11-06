// routes/predict.js
const express = require('express');
const router = express.Router();
const mlService = require('../services/mlService');

// Debug middleware for all routes
router.use((req, res, next) => {
    console.log(`📨 ${req.method} ${req.path}`, req.body ? `Body: ${JSON.stringify(req.body).substring(0, 100)}...` : '');
    next();
});

router.get('/', (req, res) => {
    console.log("🏠 GET / route accessed");
    try {
        res.render('index', { 
            error: null,
            previousInput: ''
        });
    } catch (error) {
        console.error('❌ Error rendering index:', error);
        res.status(500).render('index', {
            error: 'Sorry, there was an error loading the page. Please try again.',
            previousInput: ''
        });
    }
});

// routes/predict.js - Update the prediction result handling
router.post('/predict', async (req, res) => {
    console.log("🎯 POST /predict route hit");
    
    try {
        const { symptoms } = req.body;
        
        // Validate input
        if (!symptoms || symptoms.trim().length === 0) {
            console.log("❌ Validation failed: no symptoms provided");
            return res.render('index', {
                error: 'Please describe your symptoms.',
                previousInput: ''
            });
        }

        if (symptoms.trim().length < 3) {
            console.log("❌ Validation failed: symptoms too short");
            return res.render('index', {
                error: 'Please describe your symptoms in more detail (at least 3 characters).',
                previousInput: symptoms
            });
        }

        console.log("🔍 Processing symptoms:", symptoms.substring(0, 100) + (symptoms.length > 100 ? '...' : ''));
        
        // Get prediction from ML service
        let predictionResult;
        try {
            predictionResult = await mlService.predictDisease(symptoms);
            console.log("✅ Prediction completed:", {
                disease: predictionResult.primary_prediction,
                confidence: predictionResult.confidence,
                topPredictions: predictionResult.top_predictions?.length || 0
            });
        } catch (mlError) {
            console.error('❌ ML Service error:', mlError);
            predictionResult = getFallbackPrediction(symptoms);
            console.log("🔄 Using fallback prediction due to ML error");
        }
        
        // Use matched symptoms from prediction if available, otherwise extract
        const symptomsList = predictionResult.matched_symptoms || extractSimpleSymptoms(symptoms);
        console.log("📋 Symptoms used for prediction:", symptomsList);
        
        // Render results
        res.render('result', {
            symptoms: symptoms,
            prediction: predictionResult.primary_prediction,
            confidence: `${Math.round(predictionResult.confidence * 100)}%`,
            symptomsList: symptomsList,
            recommendations: getRecommendations(predictionResult.primary_prediction),
            severity: predictionResult.severity || getSeverity(predictionResult.primary_prediction),
            topPredictions: predictionResult.top_predictions || []
        });

    } catch (error) {
        console.error('💥 Prediction route error:', error);
        res.render('index', {
            error: 'Sorry, there was an unexpected error processing your request. Please try again.',
            previousInput: req.body.symptoms || ''
        });
    }
});

// Helper functions
function extractSimpleSymptoms(text) {
    if (!text || typeof text !== 'string') return ['No symptoms described'];
    
    const commonSymptoms = [
        'headache', 'fever', 'cough', 'cold', 'nausea', 'vomiting',
        'fatigue', 'dizziness', 'rash', 'pain', 'swelling', 'bleeding',
        'chills', 'sweating', 'weakness', 'sore throat', 'runny nose',
        'body ache', 'chest pain', 'shortness of breath', 'abdominal pain',
        'diarrhea', 'constipation', 'sneezing', 'itching', 'redness',
        'loss of appetite', 'muscle pain', 'joint pain', 'stiffness'
    ];
    
    const foundSymptoms = commonSymptoms.filter(symptom => 
        text.toLowerCase().includes(symptom)
    );
    
    return foundSymptoms.length > 0 ? foundSymptoms : ['Various symptoms described'];
}

function getFallbackPrediction(symptomsText) {
    const symptoms = symptomsText.toLowerCase();
    
    const rules = [
        {
            keywords: ['headache', 'fever', 'cough', 'cold', 'runny nose', 'sneezing'],
            disease: 'Common Cold',
            confidence: 0.85,
            severity: 'mild'
        },
        {
            keywords: ['fever', 'body ache', 'fatigue', 'chills', 'sweating', 'weakness'],
            disease: 'Influenza (Flu)',
            confidence: 0.80,
            severity: 'moderate'
        },
        {
            keywords: ['headache', 'nausea', 'sensitivity', 'light', 'sound', 'vomiting'],
            disease: 'Migraine',
            confidence: 0.75,
            severity: 'moderate'
        }
    ];

    let bestMatch = { 
        disease: 'General Medical Condition', 
        confidence: 0.5,
        severity: 'unknown'
    };
    
    for (const rule of rules) {
        const matchCount = rule.keywords.filter(keyword => 
            symptoms.includes(keyword)
        ).length;
        
        if (matchCount > 0) {
            const confidence = Math.min(rule.confidence * (matchCount / rule.keywords.length), 0.95);
            if (confidence > bestMatch.confidence) {
                bestMatch = {
                    disease: rule.disease,
                    confidence: confidence,
                    severity: rule.severity
                };
            }
        }
    }

    return {
        primary_prediction: bestMatch.disease,
        confidence: bestMatch.confidence,
        top_predictions: [bestMatch],
        severity: bestMatch.severity
    };
}

function getRecommendations(disease) {
    const recommendations = {
        'Common Cold': [
            'Get plenty of rest and sleep',
            'Drink warm fluids like tea or soup',
            'Use over-the-counter cold medications',
            'Use a humidifier to ease congestion',
            'Gargle with warm salt water for sore throat'
        ],
        'Influenza (Flu)': [
            'Rest and avoid physical exertion',
            'Stay hydrated with water and electrolyte drinks',
            'Consider antiviral medications if prescribed',
            'Use fever reducers like acetaminophen',
            'Seek medical attention if breathing difficulties occur'
        ],
        'Migraine': [
            'Rest in a dark, quiet room',
            'Apply cold compress to forehead',
            'Stay hydrated and avoid triggers',
            'Consider pain relief medication',
            'Avoid bright lights and loud noises'
        ],
        'Allergic Reaction': [
            'Avoid known allergens',
            'Use antihistamines as directed',
            'Apply cool compresses for skin reactions',
            'Seek emergency care for breathing difficulties'
        ],
        'Bronchitis': [
            'Get plenty of rest',
            'Drink warm fluids to thin mucus',
            'Use a humidifier or steam inhalation',
            'Avoid irritants like smoke and dust',
            'Consult doctor if symptoms persist'
        ],
        'Strep Throat': [
            'Get medical diagnosis with throat culture',
            'Complete full course of antibiotics if prescribed',
            'Gargle with warm salt water',
            'Drink warm liquids and rest',
            'Avoid sharing utensils or drinks'
        ],
        'General Medical Condition': [
            'Consult a healthcare professional for accurate diagnosis',
            'Monitor your symptoms and note any changes',
            'Get plenty of rest and stay hydrated',
            'Seek immediate medical attention for emergency symptoms'
        ]
    };
    
    return recommendations[disease] || [
        'Consult a healthcare professional for proper diagnosis',
        'Monitor your symptoms closely',
        'Get adequate rest and hydration',
        'Seek emergency care for severe symptoms like chest pain or difficulty breathing'
    ];
}

function getSeverity(disease) {
    const severityMap = {
        'Common Cold': 'mild',
        'Allergic Reaction': 'mild',
        'Migraine': 'moderate',
        'Influenza (Flu)': 'moderate',
        'Bronchitis': 'moderate',
        'Strep Throat': 'moderate',
        'General Medical Condition': 'unknown'
    };
    
    return severityMap[disease] || 'unknown';
}

module.exports = router;