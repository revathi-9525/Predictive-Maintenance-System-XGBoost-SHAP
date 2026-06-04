import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_data(file_path):
    """Loads the dataset from a CSV file."""
    return pd.read_csv(file_path)

def clean_data(df):
    """Handles missing values and duplicates."""
    # Even if we know none exist now, this makes the code robust for future data
    df = df.drop_duplicates()
    df = df.dropna()
    return df

def engineer_features(df):
    """Creates new features to help the model learn better."""
    # 1. Temperature Difference: How much the machine is heating up relative to the air
    df['Temp_Diff'] = df['Process temperature [K]'] - df['Air temperature [K]']
    
    # 2. Power: Torque * Rotational Speed is proportional to mechanical power
    # We use a constant to make the numbers more manageable
    df['Power'] = df['Torque [Nm]'] * df['Rotational speed [rpm]']
    
    return df

def preprocess_data(df):
    """Scales numerical features and encodes categorical ones."""
    # Define columns
    numerical_cols = ['Air temperature [K]', 'Process temperature [K]', 
                      'Rotational speed [rpm]', 'Torque [Nm]', 
                      'Tool wear [min]', 'Temp_Diff', 'Power']
    categorical_cols = ['Type']
    
    # 1. Encode Categorical ('Type')
    # L=0, M=1, H=2 (using Label Encoding for simplicity)
    le = LabelEncoder()
    df['Type'] = le.fit_transform(df['Type'])
    
    # 2. Scale Numerical Features
    # This makes all numbers live between roughly -3 and 3 so no single feature dominates
    scaler = StandardScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    
    # 3. Rename columns for XGBoost compatibility (no brackets [])
    df = df.rename(columns={
        'Air temperature [K]': 'Air_temperature',
        'Process temperature [K]': 'Process_temperature',
        'Rotational speed [rpm]': 'Rotational_speed',
        'Torque [Nm]': 'Torque',
        'Tool wear [min]': 'Tool_wear'
    })
    
    # 4. Drop unneeded columns for ML
    # UDI and Product ID are just labels, not useful for prediction
    df_processed = df.drop(['UDI', 'Product ID'], axis=1)
    
    return df_processed

if __name__ == "__main__":
    # Example execution
    raw_data = load_data('data/raw/ai4i2020.csv')
    cleaned_data = clean_data(raw_data)
    engineered_data = engineer_features(cleaned_data)
    final_data = preprocess_data(engineered_data)
    
    final_data.to_csv('data/processed/processed_data.csv', index=False)
    print("Preprocessed data saved to data/processed/processed_data.csv")
