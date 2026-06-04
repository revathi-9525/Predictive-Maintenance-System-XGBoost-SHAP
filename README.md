# Industrial Predictive Maintenance 🏭

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![XGBoost](https://img.shields.io/badge/XGBoost-black?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)

An end-to-end Machine Learning solution to monitor industrial equipment health, predict failures with 99% accuracy, and provide actionable maintenance recommendations through an interactive dashboard.

---

## 🏗️ Project Architecture

```mermaid
graph TD
    A[Raw Sensor Data] --> B[Preprocessing & Cleaning]
    B --> C[Feature Engineering]
    C --> D[Model Training - XGBoost/RF]
    D --> E[Explainability - SHAP]
    D --> F[Recommendation Engine]
    F --> G[Streamlit Dashboard]
    
    subgraph "Logic Layer"
    C
    D
    E
    F
    end
    
    subgraph "Presentation Layer"
    G
    end
```

---

## 📊 Dataset Explanation
The project uses the **AI4I 2020 Predictive Maintenance Dataset** (UCI Repository).
- **Size:** 10,000 data points.
- **Features:** Air temperature, Process temperature, Rotational speed, Torque, and Tool wear.
- **Target:** Binary classification (Machine Failure: 0 or 1).
- **Failure Types:** Tool Wear (TWF), Heat Dissipation (HDF), Power (PWF), Overstrain (OSF), and Random Failures (RNF).

---

## ⚙️ Feature Engineering
To improve model accuracy, we engineered several "smart" sensors:
1. **Temp_Diff:** (Process Temperature - Air Temperature). Captures the relative heat buildup.
2. **Power:** (Torque × Rotational Speed). Represents the physical stress applied to the machine.
3. **Type Encoding:** Converted categorical quality variants (L, M, H) into numeric features.

---

## 🤖 Model Explanation & Results
We compared **Random Forest** and **XGBoost**. XGBoost was selected as the final model due to its superior recall in predicting failures.

### Performance Metrics:
| Metric | Result |
| :--- | :--- |
| **Accuracy** | 99.0% |
| **Precision** | 90.0% |
| **Recall** | 79.4% |
| **F1-Score** | 0.84 |
| **ROC-AUC** | 0.98 |

---

## 🔍 Root Cause Analysis (SHAP)
Using SHAP values, we identified the top 3 drivers of machine failure:
1. **Mechanical Overload:** Driven by high Torque and Power.
2. **Thermal Stress:** Driven by high Temperature Difference.
3. **Component Fatigue:** Driven by high Tool Wear.

---

## 🛠️ Installation Guide

### 1. Clone the repository
```bash
git clone https://github.com/your-username/predictive-maintenance.git
cd predictive-maintenance
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage Guide

### Running the Dashboard
The most user-friendly way to interact with the project is the Streamlit dashboard:
```bash
streamlit run dashboard.py
```

### Running the Pipelines
- **Data Setup:** `python src/preprocessing.py`
- **Model Training:** `python src/modeling.py`
- **Recommendation Test:** `python run_engine_examples.py`

---

## 🖼️ Screenshots
*Dashboard Home Page*
![Home](https://via.placeholder.com/800x400?text=Dashboard+Home+Page)

*Single Machine Diagnostic*
![Diagnostic](https://via.placeholder.com/800x400?text=Single+Machine+Diagnostic)

*Batch Prediction & Risk Ranking*
![Batch](https://via.placeholder.com/800x400?text=Batch+Prediction+Analysis)

---

## 📄 License
This project is licensed under the MIT License.
