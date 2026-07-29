from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("heart_disease_model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    age = float(request.form['age'])
    sex = float(request.form['sex'])
    cp = float(request.form['cp'])
    fbs = float(request.form['fbs'])
    trestbps = float(request.form['trestbps'])
    thalach = float(request.form['thalach'])

    patient = pd.DataFrame(
        [[age, sex, cp, fbs, trestbps, thalach]],
        columns=['age', 'sex', 'cp', 'fbs', 'trestbps', 'thalach']
    )

    patient_scaled = scaler.transform(patient)

    prediction = model.predict(patient_scaled)[0]
    probability = model.predict_proba(patient_scaled)[0][1]
    if prediction == 1:
        result = f"⚠️ HIGH RISK OF HEART DISEASE <br> Disease Confidence : {probability*100:.2f}%"
        result_type = "danger"
    else:
        result = f"✅ HEALTHY <br> Healthy Confidence : {(1-probability)*100:.2f}%"
        result_type = "success"

    return render_template(
        "index.html",
        prediction=result,
        result_type=result_type
    )

if __name__ == "__main__":
    app.run(debug=True)