import pandas as pd
import numpy as np

class MaintenanceRecommendationEngine:
    def __init__(self, model):
        self.model = model
        
    def get_risk_level(self, probability, features):
        """
        Determines the risk level based on model probability and physical safety rules.
        Note: These thresholds are based on SCALED values from the processed dataset.
        """
        # 1. Rule-based "Fail-safes" (Hard thresholds on Scaled data)
        # 3.0 is roughly 3 standard deviations from the mean
        if features['Torque'] > 2.0 or features['Temp_Diff'] > 2.5:
            return "HIGH"
        if features['Tool_wear'] > 2.0:
            return "MEDIUM"
            
        # 2. Probability-based classification
        if probability >= 0.75:
            return "HIGH"
        elif 0.30 <= probability < 0.75:
            return "MEDIUM"
        else:
            return "LOW"
            
    def get_recommendation(self, risk_level):
        """
        Returns actionable advice for each risk level.
        """
        recommendations = {
            "HIGH": {
                "Action": "EMERGENCY SHUTDOWN",
                "Description": "Critical failure imminent. Stop production immediately.",
                "Schedule": "Immediate inspection required.",
                "Priority": 1
            },
            "MEDIUM": {
                "Action": "SCHEDULED MAINTENANCE",
                "Description": "Abnormal behavior detected. Machine strain is high.",
                "Schedule": "Inspect within next 8-12 hours / end of shift.",
                "Priority": 2
            },
            "LOW": {
                "Action": "NORMAL OPERATION",
                "Description": "Machine health is within optimal parameters.",
                "Schedule": "Continue standard weekly maintenance routine.",
                "Priority": 3
            }
        }
        return recommendations.get(risk_level)

    def process_machine_data(self, X_input):
        """
        Processes new sensor data and returns a full maintenance report.
        """
        # Get model probability
        prob = self.model.predict_proba(X_input)[:, 1][0]
        
        # Get risk level
        # We assume X_input is a DataFrame with 1 row
        features = X_input.iloc[0].to_dict()
        risk = self.get_risk_level(prob, features)
        
        # Get advice
        advice = self.get_recommendation(risk)
        
        return {
            "Failure_Probability": round(float(prob), 4),
            "Risk_Level": risk,
            "Recommendation": advice
        }

if __name__ == "__main__":
    print("Recommendation Engine Logic Loaded.")
