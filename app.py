import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("best_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("Student Performance Prediction")

# ----------------------------
# 1️⃣ User Inputs
# ----------------------------
gender = st.selectbox("Gender", ["male", "female"])
race = st.selectbox("Race/Ethnicity", ["group A", "group B", "group C", "group D", "group E"])
parent_education = st.selectbox("Parental Level of Education", [
    "some high school", "high school", "some college", "associate's degree", "bachelor's degree", "master's degree"])
lunch = st.selectbox("Lunch", ["standard", "free/reduced"])
test_prep = st.selectbox("Test Preparation Course", ["none", "completed"])
reading_score = st.number_input("Reading Score", min_value=0, max_value=100, value=50)
writing_score = st.number_input("Writing Score", min_value=0, max_value=100, value=50)

# ----------------------------
# 2️⃣ Encode categorical inputs
# ----------------------------
gender_encoded = 1 if gender == "male" else 0
lunch_encoded = 1 if lunch == "standard" else 0
test_prep_encoded = 1 if test_prep == "completed" else 0

race_mapping = {
    "group A": 0,
    "group B": 1,
    "group C": 2,
    "group D": 3,
    "group E": 4
}

parent_edu_mapping = {
    "some high school": 0,
    "high school": 1,
    "some college": 2,
    "associate's degree": 3,
    "bachelor's degree": 4,
    "master's degree": 5
}

race_encoded = race_mapping[race]
parent_edu_encoded = parent_edu_mapping[parent_education]

# ----------------------------
# 3️⃣ Prepare input DataFrame
# ----------------------------
input_data = pd.DataFrame([[
    gender_encoded,
    race_encoded,
    parent_edu_encoded,
    lunch_encoded,
    test_prep_encoded,
    reading_score,
    writing_score
]], columns=[
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
    "reading score",
    "writing score"
])

# ----------------------------
# 4️⃣ Make prediction
# ----------------------------
prediction = model.predict(input_data)[0]

# ----------------------------
# 5️⃣ Display result
# ----------------------------
st.success(f"Predicted Math Score: {prediction:.2f}")
