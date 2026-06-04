import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from src.recommendation_engine import MaintenanceRecommendationEngine

# Set page config
st.set_page_config(page_title="Industrial Predictive Maintenance", layout="wide")

# --- Constants & Schema Mapping ---
RAW_TO_PROCESSED = {
    'Air temperature [K]': 'Air_temperature',
    'Process temperature [K]': 'Process_temperature',
    'Rotational speed [rpm]': 'Rotational_speed',
    'Torque [Nm]': 'Torque',
    'Tool wear [min]': 'Tool_wear'
}

PROCESSED_TO_RAW = {v: k for k, v in RAW_TO_PROCESSED.items()}

# Features needed for SCALER (in exact order as fit)
SCALER_FEATURES = [
    'Air temperature [K]', 
    'Process temperature [K]', 
    'Rotational speed [rpm]', 
    'Torque [Nm]', 
    'Tool wear [min]', 
    'Temp_Diff', 
    'Power'
]

# Features needed for MODEL (in exact order as fit)
MODEL_FEATURES = [
    'Type', 
    'Air_temperature', 
    'Process_temperature', 
    'Rotational_speed', 
    'Torque', 
    'Tool_wear', 
    'Temp_Diff', 
    'Power'
]

# --- Load Assets ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('models/final_model.joblib')
        scaler = joblib.load('models/scaler.joblib')
        le = joblib.load('models/label_encoder.joblib')
        engine = MaintenanceRecommendationEngine(model)
        return model, scaler, le, engine
    except Exception as e:
        st.error(f"Error loading model assets: {e}. Please ensure you ran 'save_model.py'.")
        return None, None, None, None

model, scaler, le, engine = load_assets()

def process_data(df):
    """
    Standardizes input dataframe to be ready for the model.
    Ensures all features are numeric and correctly formatted.
    """
    df = df.copy()
    
    # 1. Map column names if they are in processed format (e.g. from a processed CSV)
    if 'Air_temperature' in df.columns and 'Air temperature [K]' not in df.columns:
        df = df.rename(columns=PROCESSED_TO_RAW)
    
    # 2. Validate required base columns
    required_base = ['Type', 'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    missing = [col for col in required_base if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # 3. Feature Engineering
    df['Temp_Diff'] = df['Process temperature [K]'] - df['Air temperature [K]']
    df['Power'] = df['Torque [Nm]'] * df['Rotational speed [rpm]']
    
    # 4. Encoding 'Type' to numeric (e.g. L -> 1, M -> 2, H -> 0 based on LabelEncoder)
    # We convert to string first to ensure consistency, then transform to int
    df['Type'] = le.transform(df['Type'].astype(str))
    
    # 5. Scaling
    # Scaler expects the original raw column names + the engineered ones
    df[SCALER_FEATURES] = scaler.transform(df[SCALER_FEATURES])
    
    # 6. Final renaming to match Model Schema (XGBoost compatible)
    df = df.rename(columns=RAW_TO_PROCESSED)
    
    # 7. Final numeric check & column order
    final_df = df[MODEL_FEATURES].apply(pd.to_numeric)
    
    return final_df

# --- SIDEBAR ---
st.sidebar.title("Navigation")
app_mode = st.sidebar.selectbox("Choose a page", ["Home", "Batch Prediction", "Single Machine Analysis"])

# --- HOME PAGE ---
if app_mode == "Home":
    st.title("🏭 Predictive Maintenance Control Center")
    st.markdown("""
    Welcome to the **AI-Powered Predictive Maintenance Dashboard**. This tool helps factory operators 
    identify potential machine failures before they happen.
    
    ### How it works:
    1. **Data Integration**: Upload your sensor data (Temperature, Torque, RPM).
    2. **AI Analysis**: Our XGBoost model analyzes the data for hidden failure patterns.
    3. **Actionable Insights**: Get specific maintenance instructions and risk levels.
    """)
    st.image("https://images.unsplash.com/photo-1581091226825-a6a2a5aee158?auto=format&fit=crop&q=80&w=1000", caption="Industrial Maintenance Monitoring")

# --- SINGLE MACHINE ANALYSIS ---
elif app_mode == "Single Machine Analysis":
    st.title("🔍 Individual Machine Diagnostic")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Sensor Inputs")
        m_type = st.selectbox("Machine Type", ["L", "M", "H"])
        air_temp = st.number_input("Air Temperature [K]", value=300.0, format="%.2f")
        proc_temp = st.number_input("Process Temperature [K]", value=310.0, format="%.2f")
        rpm = st.number_input("Rotational Speed [rpm]", value=1500)
        torque = st.number_input("Torque [Nm]", value=40.0, format="%.2f")
        tool_wear = st.number_input("Tool Wear [min]", value=0)

    if st.button("Run Diagnostic"):
        # Create input in Raw format
        input_raw = pd.DataFrame({
            'Type': [m_type],
            'Air temperature [K]': [air_temp],
            'Process temperature [K]': [proc_temp],
            'Rotational speed [rpm]': [rpm],
            'Torque [Nm]': [torque],
            'Tool wear [min]': [tool_wear]
        })
        
        try:
            # Transform data using the unified pipeline
            input_processed = process_data(input_raw)
            
            # Get AI results
            report = engine.process_machine_data(input_processed)
            
            with col2:
                st.subheader("AI Prediction Result")
                color = "green" if report['Risk_Level'] == "LOW" else "orange" if report['Risk_Level'] == "MEDIUM" else "red"
                st.markdown(f"### Risk Level: :{color}[{report['Risk_Level']}]")
                st.metric("Failure Probability", f"{report['Failure_Probability']*100:.2f}%")
                
                st.info(f"**Action:** {report['Recommendation']['Action']}")
                st.write(report['Recommendation']['Description'])
                st.warning(f"**Schedule:** {report['Recommendation']['Schedule']}")
                
                # Debug Info
                with st.expander("🛠️ View Processed Feature Values (Debug)"):
                    st.write("These are the numerical values sent to the model after encoding and scaling:")
                    st.dataframe(input_processed)
                    st.write("Column Types:", input_processed.dtypes)

        except Exception as e:
            st.error(f"Processing Error: {e}")

# --- BATCH PREDICTION ---
elif app_mode == "Batch Prediction":
    st.title("📊 Batch Sensor Analysis")
    uploaded_file = st.file_uploader("Upload Sensor Data (CSV)", type="csv")
    
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            st.success("File uploaded successfully!")
            
            if st.button("Process Batch Analysis"):
                with st.spinner("Analyzing sensors..."):
                    X_processed = process_data(data)
                    probs = model.predict_proba(X_processed)[:, 1]
                    
                    data['Failure_Probability'] = np.round(probs * 100, 2)
                    
                    def get_risk(p):
                        if p >= 75: return "HIGH 🔴"
                        if p >= 30: return "MEDIUM 🟠"
                        return "LOW 🟢"
                    
                    data['Risk_Level'] = data['Failure_Probability'].apply(get_risk)
                    
                    st.divider()
                    st.subheader("🔥 Top 10 High-Risk Machines")
                    st.dataframe(data.sort_values(by='Failure_Probability', ascending=False)[['Risk_Level', 'Failure_Probability'] + [c for c in data.columns if c not in ['Risk_Level', 'Failure_Probability', 'UDI', 'Product ID']]].head(10))
                    
                    st.divider()
                    vcol1, vcol2 = st.columns(2)
                    with vcol1:
                        st.subheader("Risk Distribution")
                        fig, ax = plt.subplots()
                        sns.countplot(data=data, x='Risk_Level', order=["LOW 🟢", "MEDIUM 🟠", "HIGH 🔴"], ax=ax, palette={'LOW 🟢':'green', 'MEDIUM 🟠':'orange', 'HIGH 🔴':'red'})
                        st.pyplot(fig)
                    with vcol2:
                        st.subheader("Global Feature Importance")
                        feat_importances = pd.Series(model.feature_importances_, index=X_processed.columns)
                        fig, ax = plt.subplots()
                        feat_importances.nlargest(10).plot(kind='barh', ax=ax, color='skyblue')
                        st.pyplot(fig)
        
        except Exception as e:
            st.error(f"❌ Batch Processing Failed: {e}")
