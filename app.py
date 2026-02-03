import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("titanic_random_forest.pkl")

st.title("🚢 Titanic Survival Prediction (Random Forest)")

# User inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.slider("Siblings/Spouses Aboard", 0, 8, 0)
parch = st.slider("Parents/Children Aboard", 0, 6, 0)
fare = st.slider("Fare", 0, 500, 50)
embarked = st.selectbox("Embarked", ["C", "Q", "S"])

# Encode inputs
sex_val = 1 if sex == "male" else 0
embarked_map = {"C":0, "Q":1, "S":2}
embarked_val = embarked_map[embarked]

features = np.array([[pclass, sex_val, age, sibsp, parch, fare, embarked_val]])

# Prediction
prediction = model.predict(features)[0]
prob = model.predict_proba(features)[0]

st.write("### Prediction:", "Survived 🟢" if prediction == 1 else "Did Not Survive 🔴")
st.write("### Probability:", f"Survival: {prob[1]*100:.2f}% | Non-Survival: {prob[0]*100:.2f}%")