import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib  # Used to save the model for later use

# --- STEP 1: LOAD DATA ---
print("Loading Dataset...")
try:
    # Ensure 'heart.csv' is in the same folder as this script
    df = pd.read_csv('heart.csv')

except FileNotFoundError:
    print("❌ Error: 'heart.csv' not found. Please download it and place it in this folder.")
    exit()

# --- STEP 2: PREPROCESSING ---
# Split data into Features (X) and Target (y)
X = df.drop('target', axis=1)  # All columns except the answer
y = df['target']  # The answer (1=Disease, 0=Healthy)

# Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the data (Normalize numbers so Age=60 and Chol=200 are treated equally)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- STEP 3: TRAIN MODEL ---
print("\nTraining the AI Model...")
model = LogisticRegression()
model.fit(X_train_scaled, y_train)
print("✅ Model Trained!")

# --- STEP 4: EVALUATION ---
print("\n--- Model Performance Report ---")
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"🎯 Accuracy: {accuracy * 100:.2f}%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# --- STEP 5: SAVE THE MODEL (For Client Delivery) ---
# We save the trained model and the scaler so we can use them in a Web App later
joblib.dump(model, 'heart_disease_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\n💾 Model saved as 'heart_disease_model.pkl'. Ready for deployment!")


# --- STEP 6: PREDICTION SYSTEM (Demo) ---
def predict_heart_disease():
    print("\n--- 🏥 LIVE PREDICTION DEMO 🏥 ---")
    print("Enter patient details below:")

    # Simple input collection (In a real app, this comes from a Website Form)
    try:
        age = float(input("Age: "))
        sex = float(input("Sex (1=Male, 0=Female): "))
        cp = float(input("Chest Pain Level (1-5): "))
        fbs = float(input("Fasting Blood Sugar > 120 (1=True, 0=False): "))
        trestbps = float(input("Blood Pressure (enter 90-200): "))
        thalach = float(input("Max Heart Rate (enter 90-190): "))


        # Prepare data for prediction
        patient_data = np.array(
            [[age, sex, cp, fbs, trestbps, thalach]])

        # Scale the input using the same scaler we used for training
        patient_data_scaled = scaler.transform(patient_data)

        # Predict
        prediction = model.predict(patient_data_scaled)
        probability = model.predict_proba(patient_data_scaled)[0][1]  # Probability of being positive

        print("\n-----------------------------")
        if prediction[0] == 1:
            print(f"⚠️ RESULT: HIGH RISK of Heart Disease detected.")
            print(f"📊 Disease Confidence: {probability * 100:.2f}%")
        else:
            print(f"✅ RESULT: HEALTHY (No Heart Disease detected).")
            print(f"📊 Healthy Confidence: {(1 - probability) * 100:.2f}%")
        print("-----------------------------")

    except ValueError:
        print("Invalid input! Please enter numbers only.")

# Uncomment the line below to run the manual test:
predict_heart_disease()