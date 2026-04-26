import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pickle
import os
import joblib   # ✅ ADDED

# ----------------------
# Define your model class
# ----------------------
class DepressionPredictor(nn.Module):
    def __init__(self, input_dim):
        super(DepressionPredictor, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.sigmoid(self.output(x))

# ----------------------
# Setup page configuration
# ----------------------
st.set_page_config(page_title="Depression Prediction App", page_icon="🧠")

# ----------------------
# Load or create necessary files
# ----------------------

# ✅ LOAD COLUMN ORDER (NEW)
if os.path.exists('columns.pkl'):
    columns = joblib.load('columns.pkl')
else:
    st.error("columns.pkl not found. Please run training again.")
    st.stop()

# Check if preprocessor file exists
if os.path.exists('preprocessor.pkl'):
    with open('preprocessor.pkl', 'rb') as f:
        try:
            preprocessor = pickle.load(f)
        except Exception as e:
            st.error(f"Error loading preprocessor: {e}")
            st.stop()
else:
    st.error("Preprocessor file not found. Please run the training script first.")
    st.stop()

# Check if model file exists
if os.path.exists('depression_model.pth'):
    try:
        # ✅ FIXED: use correct columns instead of dummy hardcoded dict
        dummy_data = pd.DataFrame([{col: 0 for col in columns}])
        transformed_dummy = preprocessor.transform(dummy_data)
        input_dim = transformed_dummy.shape[1]

        model = DepressionPredictor(input_dim)
        model.load_state_dict(torch.load('depression_model.pth', map_location=torch.device('cpu')))
        model.eval()
    except Exception as e:
        st.error(f"Error initializing model: {e}")
        st.stop()
else:
    st.error("Model file not found. Please run the training script first.")
    st.stop()

# ----------------------
# Streamlit UI
# ----------------------
st.title("🧠 Depression Prediction App")
st.markdown("Fill in your details below:")

col1, col2 = st.columns(2)

with col1:
    name = st.text_input("Name", "John")
    city = st.text_input("City", "Mumbai")
    profession = st.text_input("Profession", "Student")
    degree = st.text_input("Degree", "BSc")
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.slider("Age", 10, 100, 25)
    academic_pressure = st.slider("Academic Pressure", 0.0, 5.0, 2.5)
    work_pressure = st.slider("Work Pressure", 0.0, 5.0, 2.5)
    cgpa = st.slider("CGPA", 0.0, 10.0, 7.0)

with col2:
    diet = st.selectbox("Dietary Habits", ["Moderate", "Healthy", "Unhealthy"])
    status = st.selectbox("Working Status", ["Working Professional", "Student"])
    suicidal_thoughts = st.selectbox("Ever had suicidal thoughts?", ["Yes", "No"])
    family_history = st.selectbox("Family history of mental illness?", ["Yes", "No"])
    study_satisfaction = st.slider("Study Satisfaction", 0.0, 5.0, 2.5)
    job_satisfaction = st.slider("Job Satisfaction", 0.0, 5.0, 2.5)
    sleep_duration_numeric = st.slider("Sleep Duration (hours)", 0.0, 12.0, 7.0)
    work_study_hours = st.slider("Work/Study Hours", 0.0, 24.0, 8.0)
    financial_stress = st.slider("Financial Stress", 0.0, 5.0, 2.5)

# ----------------------
# Prepare input dataframe
# ----------------------
input_data = pd.DataFrame([{
    'Name': name,
    'City': city,
    'Profession': profession,
    'Dietary Habits': diet,
    'Degree': degree,
    'Gender': gender,
    'Working Professional or Student': status,
    'Have you ever had suicidal thoughts ?': suicidal_thoughts,
    'Family History of Mental Illness': family_history,
    'Age': age,
    'Academic Pressure': academic_pressure,
    'Work Pressure': work_pressure,
    'CGPA': cgpa,
    'Study Satisfaction': study_satisfaction,
    'Job Satisfaction': job_satisfaction,
    'sleep_duration_numeric': sleep_duration_numeric,
    'Work/Study Hours': work_study_hours,
    'Financial Stress': financial_stress
}])

# ----------------------
# Preprocess and predict
# ----------------------
if st.button("Predict Depression Risk"):
    try:
        # ✅ ALIGN COLUMNS (CRITICAL FIX)
        input_data = input_data.reindex(columns=columns, fill_value=0)

        processed_input = preprocessor.transform(input_data)
        input_tensor = torch.tensor(
            processed_input.toarray() if hasattr(processed_input, 'toarray') else processed_input,
            dtype=torch.float32
        )

        with torch.no_grad():
            prediction = model(input_tensor).item()
            risk_level = "High" if prediction > 0.75 else "Medium" if prediction > 0.5 else "Low"

        st.markdown("---")
        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            if risk_level == "High":
                color = "red"
            elif risk_level == "Medium":
                color = "orange"
            else:
                color = "green"

            st.markdown(f"""
            <div style="text-align: center;">
                <h3 style="color: {color};">Risk Level: {risk_level}</h3>
                <div style="background-color: #f0f0f0; border-radius: 5px; height: 20px; width: 100%;">
                    <div style="background-color: {color}; width: {prediction*100}%; height: 100%; border-radius: 5px;"></div>
                </div>
                <p>Depression Probability: {prediction:.2f} ({prediction*100:.1f}%)</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        if risk_level == "High":
            st.warning("⚠️ It seems you might be at high risk for depression. Consider talking to a mental health professional.")
        elif risk_level == "Medium":
            st.info("ℹ️ Your results show some risk factors for depression.")
        else:
            st.success("✅ Your depression risk appears to be low.")

    except Exception as e:
        st.error(f"Error during prediction: {e}")
        st.write(f"Columns expected: {columns}")
        st.write(f"Input columns: {input_data.columns.tolist()}")