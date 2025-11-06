// services/nlpService.js
const natural = require('natural');
const compromise = require('compromise');

class NLPService {
    constructor() {
        this.tokenizer = new natural.WordTokenizer();
        this.stemmer = natural.PorterStemmer;
        this.medicalTerms = this.loadMedicalTerms();
    }

    loadMedicalTerms() {
        return new Set([
            'headache', 'fever', 'cough', 'nausea', 'vomiting', 'fatigue',
            'pain', 'dizziness', 'rash', 'swelling', 'bleeding', 'infection',
            'cold', 'flu', 'migraine', 'allergy', 'asthma', 'diabetes',
            'hypertension', 'arthritis', 'depression', 'anxiety'
            // Add more medical terms from your dataset
        ]);
    }

    async analyzeSymptoms(paragraph) {
        // Step 1: Extract key symptoms from paragraph
        const extractedSymptoms = this.extractSymptoms(paragraph);
        
        // Step 2: Normalize and process symptoms
        const processedSymptoms = this.processSymptoms(extractedSymptoms);
        
        // Step 3: Predict disease (this will be your ML model integration)
        const prediction = await this.predictDisease(processedSymptoms, paragraph);
        
        return prediction;
    }

    extractSymptoms(text) {
        const doc = compromise(text.toLowerCase());
        
        // Extract symptoms using NLP patterns
        const symptoms = [];
        
        // Pattern 1: "I have [symptom]"
        const havePattern = doc.match('#Pronoun have [#Adjective]? [#Noun]');
        symptoms.push(...havePattern.out('array'));
        
        // Pattern 2: "feeling [symptom]"
        const feelingPattern = doc.match('feeling [#Adjective]');
        symptoms.push(...feelingPattern.out('array'));
        
        // Pattern 3: Direct symptom mentions
        const words = this.tokenizer.tokenize(text.toLowerCase());
        const medicalSymptoms = words.filter(word => 
            this.medicalTerms.has(this.stemmer.stem(word))
        );
        symptoms.push(...medicalSymptoms);
        
        // Remove duplicates and clean
        return [...new Set(symptoms.map(s => s.trim().toLowerCase()))].filter(s => s.length > 2);
    }

    processSymptoms(symptoms) {
        return symptoms.map(symptom => ({
            original: symptom,
            stemmed: this.stemmer.stem(symptom),
            normalized: this.normalizeSymptom(symptom)
        }));
    }

    normalizeSymptom(symptom) {
        const synonymMap = {
            'headache': 'head pain',
            'fever': 'elevated temperature',
            'nausea': 'sick to stomach',
            'vomiting': 'throwing up',
            'fatigue': 'tiredness'
        };
        return synonymMap[symptom] || symptom;
    }

    async predictDisease(processedSymptoms, originalText) {
        // This is where you integrate your ML model
        // For now, using a rule-based approach with mock data
        
        const diseaseMapping = {
            'fever,cough,headache': { disease: 'Common Cold', confidence: 0.85, severity: 'mild' },
            'fever,body ache,fatigue': { disease: 'Influenza', confidence: 0.78, severity: 'moderate' },
            'headache,nausea,sensitivity light': { disease: 'Migraine', confidence: 0.82, severity: 'moderate' },
            'rash,itching,swelling': { disease: 'Allergic Reaction', confidence: 0.75, severity: 'mild' }
        };

        const symptomString = processedSymptoms.map(s => s.stemmed).sort().join(',');
        
        // Simple matching - replace this with your actual model
        let bestMatch = { disease: 'Unknown Condition', confidence: 0.5, severity: 'unknown' };
        
        for (const [key, value] of Object.entries(diseaseMapping)) {
            const matchCount = key.split(',').filter(symptom => 
                symptomString.includes(symptom)
            ).length;
            
            const confidence = matchCount / key.split(',').length;
            
            if (confidence > bestMatch.confidence) {
                bestMatch = {
                    disease: value.disease,
                    confidence: Math.round(confidence * 100),
                    severity: value.severity
                };
            }
        }

        return {
            disease: bestMatch.disease,
            confidence: `${bestMatch.confidence}%`,
            extractedSymptoms: processedSymptoms.map(s => s.original),
            severity: bestMatch.severity,
            recommendations: this.getRecommendations(bestMatch.disease, bestMatch.severity)
        };
    }

    getRecommendations(disease, severity) {
        const recommendations = {
            'Common Cold': [
                'Get plenty of rest',
                'Drink fluids and stay hydrated',
                'Use over-the-counter cold medications',
                'Use a humidifier'
            ],
            'Influenza': [
                'Rest and hydrate',
                'Consider antiviral medications',
                'Monitor your temperature',
                'Seek medical attention if symptoms worsen'
            ],
            'Migraine': [
                'Rest in a dark, quiet room',
                'Stay hydrated',
                'Avoid triggers like bright lights',
                'Consider pain relief medication'
            ],
            'Allergic Reaction': [
                'Avoid known allergens',
                'Use antihistamines',
                'Apply cool compresses for skin reactions',
                'Seek emergency care for breathing difficulties'
            ]
        };

        return recommendations[disease] || [
            'Consult a healthcare professional',
            'Monitor your symptoms',
            'Get adequate rest and hydration'
        ];
    }
}

module.exports = new NLPService();