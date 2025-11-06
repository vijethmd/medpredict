// services/mlService.js
const { spawn } = require('child_process');
const path = require('path');

class MLService {
    async predictDisease(symptomsText) {
        console.log("🤖 ML Service: Starting prediction for symptoms");
        
        return new Promise((resolve, reject) => {
            const timeout = setTimeout(() => {
                console.log("⏰ Python process timeout - using enhanced fallback");
                resolve(this.getEnhancedFallbackPrediction(symptomsText));
            }, 8000);

            try {
                const pythonProcess = spawn('python3', [
                    path.join(__dirname, '../simple_predict.py'),
                    symptomsText
                ]);

                let result = '';
                let error = '';

                pythonProcess.stdout.on('data', (data) => {
                    result += data.toString();
                });

                pythonProcess.stderr.on('data', (data) => {
                    error += data.toString();
                });

                pythonProcess.on('close', (code) => {
                    clearTimeout(timeout);
                    
                    if (code === 0 && result) {
                        try {
                            const prediction = JSON.parse(result);
                            console.log("✅ Python prediction successful");
                            
                            // Only use Python prediction if confidence is reasonable
                            if (prediction.confidence > 0.6) {
                                resolve(prediction);
                            } else {
                                console.log("❌ Python confidence too low, using enhanced fallback");
                                resolve(this.getEnhancedFallbackPrediction(symptomsText));
                            }
                        } catch (parseError) {
                            console.error('❌ Error parsing Python output:', parseError);
                            resolve(this.getEnhancedFallbackPrediction(symptomsText));
                        }
                    } else {
                        console.error('❌ Python process failed');
                        resolve(this.getEnhancedFallbackPrediction(symptomsText));
                    }
                });

                pythonProcess.on('error', (error) => {
                    clearTimeout(timeout);
                    console.error('❌ Failed to start Python process:', error);
                    resolve(this.getEnhancedFallbackPrediction(symptomsText));
                });

            } catch (error) {
                clearTimeout(timeout);
                console.error('❌ ML Service setup error:', error);
                resolve(this.getEnhancedFallbackPrediction(symptomsText));
            }
        });
    }

    getEnhancedFallbackPrediction(symptomsText) {
        console.log("🔄 Using enhanced fallback prediction");
        const symptoms = symptomsText.toLowerCase();
        
        // Enhanced disease patterns with cardiac conditions
        const diseasePatterns = [
            // Cardiac Conditions
            {
                disease: 'Cardiac Condition',
                requiredSymptoms: ['chest pain', 'chest pressure', 'heart palpitations', 'shortness breath'],
                primarySymptoms: ['pain left arm', 'pain jaw', 'sweating', 'dizziness', 'nausea'],
                secondarySymptoms: ['fatigue', 'swelling ankles', 'irregular heartbeat', 'lightheadedness', 'fainting'],
                baseConfidence: 0.82,
                severity: 'high',
                description: 'Condition affecting the heart or cardiovascular system'
            },
            {
                disease: 'Angina',
                requiredSymptoms: ['chest pain', 'chest pressure'],
                primarySymptoms: ['pain left arm', 'shortness breath', 'fatigue'],
                secondarySymptoms: ['nausea', 'sweating', 'dizziness', 'pain jaw'],
                baseConfidence: 0.80,
                severity: 'high',
                description: 'Chest pain caused by reduced blood flow to the heart'
            },
            {
                disease: 'Heart Palpitations',
                requiredSymptoms: ['heart palpitations', 'irregular heartbeat'],
                primarySymptoms: ['racing heart', 'fluttering chest', 'skipping beats'],
                secondarySymptoms: ['anxiety', 'dizziness', 'shortness breath', 'lightheadedness'],
                baseConfidence: 0.75,
                severity: 'moderate',
                description: 'Abnormal awareness of heart beating'
            },
            {
                disease: 'Heart Failure Symptoms',
                requiredSymptoms: ['shortness breath', 'fatigue'],
                primarySymptoms: ['swelling ankles', 'swelling legs', 'rapid weight gain'],
                secondarySymptoms: ['irregular heartbeat', 'persistent cough', 'wheezing', 'nausea'],
                baseConfidence: 0.78,
                severity: 'high',
                description: 'Condition where heart doesn\'t pump blood effectively'
            },
            {
                disease: 'Anxiety Attack',
                requiredSymptoms: ['anxiety', 'heart palpitations'],
                primarySymptoms: ['chest pain', 'shortness breath', 'sweating'],
                secondarySymptoms: ['trembling', 'dizziness', 'nausea', 'fear'],
                baseConfidence: 0.77,
                severity: 'moderate',
                description: 'Sudden episode of intense fear or anxiety'
            },
            // Respiratory Conditions
            {
                disease: 'Common Cold',
                requiredSymptoms: ['runny nose', 'sneezing'],
                primarySymptoms: ['sore throat', 'congestion', 'cough'],
                secondarySymptoms: ['headache', 'mild fever', 'fatigue'],
                baseConfidence: 0.85,
                severity: 'mild',
                description: 'Viral infection of the upper respiratory tract'
            },
            {
                disease: 'Influenza (Flu)',
                requiredSymptoms: ['fever', 'body ache'],
                primarySymptoms: ['chills', 'fatigue', 'headache'],
                secondarySymptoms: ['cough', 'sore throat', 'weakness', 'sweating'],
                baseConfidence: 0.88,
                severity: 'moderate',
                description: 'Viral infection affecting respiratory system'
            },
            {
                disease: 'Bronchitis',
                requiredSymptoms: ['cough'],
                primarySymptoms: ['chest congestion', 'shortness breath', 'wheezing'],
                secondarySymptoms: ['fatigue', 'mild fever', 'chest pain', 'sore throat'],
                baseConfidence: 0.75,
                severity: 'moderate',
                description: 'Inflammation of bronchial tubes'
            },
            {
                disease: 'COVID-19',
                requiredSymptoms: ['fever', 'cough'],
                primarySymptoms: ['shortness breath', 'fatigue', 'loss taste', 'loss smell'],
                secondarySymptoms: ['body ache', 'sore throat', 'headache', 'congestion'],
                baseConfidence: 0.82,
                severity: 'moderate',
                description: 'Viral respiratory illness'
            },
            {
                disease: 'Sinus Infection',
                requiredSymptoms: ['facial pain', 'congestion'],
                primarySymptoms: ['headache', 'nasal discharge', 'pressure'],
                secondarySymptoms: ['cough', 'fever', 'fatigue', 'bad breath'],
                baseConfidence: 0.80,
                severity: 'moderate',
                description: 'Inflammation or infection of sinuses'
            },
            // Neurological Conditions
            {
                disease: 'Migraine',
                requiredSymptoms: ['headache'],
                primarySymptoms: ['sensitivity light', 'sensitivity sound', 'nausea'],
                secondarySymptoms: ['vomiting', 'aura', 'dizziness'],
                baseConfidence: 0.82,
                severity: 'moderate',
                description: 'Neurological condition causing severe headaches'
            },
            {
                disease: 'Tension Headache',
                requiredSymptoms: ['headache'],
                primarySymptoms: ['pressure', 'tightness', 'tenderness'],
                secondarySymptoms: ['stress', 'fatigue', 'neck pain'],
                baseConfidence: 0.78,
                severity: 'mild',
                description: 'Common headache from muscle tension'
            },
            // Gastrointestinal Conditions
            {
                disease: 'Food Poisoning',
                requiredSymptoms: ['nausea', 'vomiting'],
                primarySymptoms: ['diarrhea', 'abdominal pain'],
                secondarySymptoms: ['fever', 'weakness', 'loss appetite', 'cramps'],
                baseConfidence: 0.85,
                severity: 'moderate',
                description: 'Illness from contaminated food or water'
            },
            // Throat Conditions
            {
                disease: 'Strep Throat',
                requiredSymptoms: ['sore throat', 'fever'],
                primarySymptoms: ['swollen glands', 'difficulty swallowing'],
                secondarySymptoms: ['headache', 'nausea', 'loss appetite', 'rash'],
                baseConfidence: 0.83,
                severity: 'moderate',
                description: 'Bacterial infection causing throat inflammation'
            },
            // Allergic Conditions
            {
                disease: 'Allergic Reaction',
                requiredSymptoms: ['rash', 'itching'],
                primarySymptoms: ['swelling', 'redness', 'sneezing'],
                secondarySymptoms: ['watery eyes', 'runny nose', 'hives'],
                baseConfidence: 0.80,
                severity: 'mild',
                description: 'Immune system response to allergens'
            }
        ];

        let bestMatch = { 
            disease: 'General Medical Condition', 
            confidence: 0.60,
            severity: 'unknown',
            matchedSymptoms: [],
            description: 'Please consult a healthcare professional for accurate diagnosis'
        };

        // Calculate confidence for each disease pattern
        const allMatches = diseasePatterns.map(pattern => {
            // Check required symptoms
            const hasRequiredSymptoms = pattern.requiredSymptoms.some(symptom => 
                symptoms.includes(symptom)
            );
            
            if (!hasRequiredSymptoms) {
                return null; // Skip if required symptoms are missing
            }

            const primaryMatches = pattern.primarySymptoms.filter(symptom => 
                symptoms.includes(symptom)
            ).length;
            
            const secondaryMatches = pattern.secondarySymptoms.filter(symptom => 
                symptoms.includes(symptom)
            ).length;

            const totalMatches = primaryMatches + secondaryMatches;

            // Enhanced confidence calculation with stricter rules
            let confidence = pattern.baseConfidence;
            
            // Primary symptoms are more important
            if (primaryMatches > 0) {
                confidence += (primaryMatches / pattern.primarySymptoms.length) * 0.25;
            }
            
            // Secondary symptoms add less weight
            if (secondaryMatches > 0) {
                confidence += (secondaryMatches / pattern.secondarySymptoms.length) * 0.15;
            }

            // Bonus for having multiple matching symptoms
            if (totalMatches >= 3) {
                confidence += 0.08;
            }
            if (totalMatches >= 5) {
                confidence += 0.10;
            }

            // Penalize bronchitis to prevent over-matching
            if (pattern.disease === 'Bronchitis') {
                confidence -= 0.10;
                if (!symptoms.includes('chest') && !symptoms.includes('wheezing')) {
                    confidence -= 0.15;
                }
            }

            // Cap confidence
            confidence = Math.min(confidence, 0.95);
            confidence = Math.max(confidence, 0.3);

            // Get matched symptoms for display
            const matchedSymptoms = [
                ...pattern.requiredSymptoms.filter(s => symptoms.includes(s)),
                ...pattern.primarySymptoms.filter(s => symptoms.includes(s)),
                ...pattern.secondarySymptoms.filter(s => symptoms.includes(s))
            ];

            return {
                disease: pattern.disease,
                confidence: Math.round(confidence * 100) / 100,
                severity: pattern.severity,
                matchedSymptoms: matchedSymptoms,
                matchCount: totalMatches,
                description: pattern.description
            };
        }).filter(match => match !== null && match.confidence > 0.5)
          .sort((a, b) => b.confidence - a.confential);

        // Get best match
        if (allMatches.length > 0) {
            bestMatch = allMatches[0];
            
            // Ensure we don't default to bronchitis without strong evidence
            if (bestMatch.disease === 'Bronchitis' && bestMatch.confidence < 0.7) {
                const alternative = allMatches.find(match => 
                    match.disease !== 'Bronchitis' && match.confidence > 0.65
                );
                if (alternative) {
                    bestMatch = alternative;
                }
            }
        } else {
            bestMatch = this.getContextBasedPrediction(symptomsText);
        }

        console.log(`🎯 Best match: ${bestMatch.disease} (${bestMatch.confidence})`);

        return {
            primary_prediction: bestMatch.disease,
            confidence: bestMatch.confidence,
            top_predictions: allMatches.slice(0, 4),
            severity: bestMatch.severity,
            matched_symptoms: bestMatch.matchedSymptoms,
            description: bestMatch.description
        };
    }

    getContextBasedPrediction(symptomsText) {
        const symptoms = symptomsText.toLowerCase();
        
        // More specific context-based fallback
        if (symptoms.includes('fever') && symptoms.includes('cough') && symptoms.includes('shortness')) {
            return {
                disease: 'Respiratory Infection',
                confidence: 0.75,
                severity: 'moderate',
                matchedSymptoms: ['fever', 'cough', 'shortness of breath'],
                description: 'Infection affecting the respiratory system'
            };
        } else if (symptoms.includes('headache') && symptoms.includes('nausea') && symptoms.includes('sensitivity')) {
            return {
                disease: 'Headache Disorder',
                confidence: 0.72,
                severity: 'moderate',
                matchedSymptoms: ['headache', 'nausea', 'sensitivity'],
                description: 'Condition characterized by recurrent headaches'
            };
        } else if ((symptoms.includes('abdominal') || symptoms.includes('stomach')) && 
                  (symptoms.includes('nausea') || symptoms.includes('vomiting'))) {
            return {
                disease: 'Gastrointestinal Issue',
                confidence: 0.70,
                severity: 'moderate',
                matchedSymptoms: ['abdominal discomfort', 'nausea'],
                description: 'Problem affecting the digestive system'
            };
        } else if (symptoms.includes('rash') || symptoms.includes('itching')) {
            return {
                disease: 'Skin Condition',
                confidence: 0.68,
                severity: 'mild',
                matchedSymptoms: ['skin symptoms'],
                description: 'Condition affecting the skin'
            };
        } else if (symptoms.includes('chest') && symptoms.includes('pain')) {
            return {
                disease: 'Chest Pain Condition',
                confidence: 0.70,
                severity: 'high',
                matchedSymptoms: ['chest pain'],
                description: 'Condition involving chest discomfort - seek medical attention'
            };
        } else {
            return {
                disease: 'General Medical Condition',
                confidence: 0.60,
                severity: 'unknown',
                matchedSymptoms: ['various symptoms'],
                description: 'Please consult a healthcare professional for accurate diagnosis'
            };
        }
    }
}

module.exports = new MLService();