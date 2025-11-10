import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Page configuration
st.set_page_config(page_title="🦠 Flu Type Identification Dashboard", layout="wide")

st.title("🦠 Flu Type Identification Dashboard")
st.markdown("Predict different types of flu based on symptoms using machine learning.")

# Load dataset
try:
    df = pd.read_csv("flu_realistic_200.csv")
except FileNotFoundError:
    st.error("⚠️ Dataset not found! Please make sure 'flu_realistic_200.csv' is in the same folder as this script.")
    st.stop()

# Encode categorical data
le = LabelEncoder()
df_encoded = df.copy()

for col in df_encoded.columns:
    if df_encoded[col].dtype == 'object' and col != 'Flu_Type':
        df_encoded[col] = le.fit_transform(df_encoded[col])

# Encode target separately
target_encoder = LabelEncoder()
df_encoded["Flu_Type"] = target_encoder.fit_transform(df_encoded["Flu_Type"])

# Train-test split
X = df_encoded.drop("Flu_Type", axis=1)
y = df_encoded["Flu_Type"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Accuracy display
accuracy = model.score(X_test, y_test) * 100
st.markdown(f"### ✅ Model Accuracy: **{accuracy:.2f}%**")

# -------------------------------------------
# 📊 VISUALIZATIONS
# -------------------------------------------
st.markdown("### 📈 Flu Data Insights")

col1, col2 = st.columns(2)

# 1️⃣ Flu Type Distribution
with col1:
    fig, ax = plt.subplots()
    sns.countplot(x='Flu_Type', data=df, palette='cool')
    plt.title("Flu Type Distribution")
    plt.xlabel("Flu Type")
    plt.ylabel("Count")
    st.pyplot(fig)

# 2️⃣ Correlation Heatmap
with col2:
    fig, ax = plt.subplots()
    sns.heatmap(pd.get_dummies(df.drop(columns='Flu_Type')).corr(), cmap='coolwarm', annot=False)
    plt.title("Symptom Correlation Heatmap")
    st.pyplot(fig)

# -------------------------------------------
# 🔮 PREDICTION SECTION
# -------------------------------------------
st.markdown("### 🧍 Predict Flu Type")

col1, col2, col3 = st.columns(3)
with col1:
    fever = st.selectbox("Fever", ["None", "Mild", "High"])
with col2:
    cough = st.selectbox("Cough", ["None", "Mild", "Severe"])
with col3:
    body_pain = st.selectbox("Body Pain", ["No", "Yes"])

col4, col5, col6 = st.columns(3)
with col4:
    headache = st.selectbox("Headache", ["No", "Yes"])
with col5:
    fatigue = st.selectbox("Fatigue", ["None", "Low", "Medium", "High"])
with col6:
    sore_throat = st.selectbox("Sore Throat", ["No", "Yes"])

nasal_congestion = st.selectbox("Nasal Congestion", ["No", "Yes"])

# Prepare new input
new_data = pd.DataFrame({
    'Fever': [fever],
    'Cough': [cough],
    'BodyPain': [body_pain],
    'Headache': [headache],
    'Fatigue': [fatigue],
    'SoreThroat': [sore_throat],
    'NasalCongestion': [nasal_congestion]
})

# Encode new input
for col in new_data.columns:
    new_data[col] = le.fit_transform(new_data[col])

# Predict
if st.button("🔍 Predict Flu Type"):
    prediction = model.predict(new_data)[0]
    flu_name = target_encoder.inverse_transform([prediction])[0]
    st.success(f"Predicted Flu Type: **{flu_name}**")
