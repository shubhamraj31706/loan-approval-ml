from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load models and artifacts
try:
    lr_model = joblib.load('models/logistic_model.pkl')
    rf_model = joblib.load('models/rf_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    feature_cols = joblib.load('models/feature_cols.pkl')
except Exception as e:
    print("Error loading models. Run model_builder.py first.", e)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Mappings based on alphabetical LabelEncoder behavior
        gender_map = {'Female': 0, 'Male': 1}
        married_map = {'No': 0, 'Yes': 1}
        education_map = {'Graduate': 0, 'Not Graduate': 1}
        self_employed_map = {'No': 0, 'Yes': 1}
        property_area_map = {'Rural': 0, 'Semiurban': 1, 'Urban': 2}
        
        # Parse inputs
        input_data = {
            'Gender': gender_map.get(data.get('Gender', 'Male'), 1),
            'Married': married_map.get(data.get('Married', 'Yes'), 1),
            'Dependents': int(str(data.get('Dependents', '0')).replace('3+', '3')),
            'Education': education_map.get(data.get('Education', 'Graduate'), 0),
            'Self_Employed': self_employed_map.get(data.get('Self_Employed', 'No'), 0),
            'ApplicantIncome': float(data.get('ApplicantIncome', 0)),
            'CoapplicantIncome': float(data.get('CoapplicantIncome', 0)),
            'LoanAmount': float(data.get('LoanAmount', 0)),
            'Loan_Amount_Term': float(data.get('Loan_Amount_Term', 360)),
            'Credit_History': float(data.get('Credit_History', 1.0)),
            'Property_Area': property_area_map.get(data.get('Property_Area', 'Urban'), 2)
        }
        
        # Create DataFrame to match feature columns
        df = pd.DataFrame([input_data])[feature_cols]
        
        # Scale
        df_scaled = scaler.transform(df)
        
        # Predict Logistic Regression
        lr_prob = lr_model.predict_proba(df_scaled)[0]
        lr_pred = lr_model.predict(df_scaled)[0]
        
        # Predict Random Forest
        rf_prob = rf_model.predict_proba(df_scaled)[0]
        rf_pred = rf_model.predict(df_scaled)[0]
        
        response = {
            'logistic_regression': {
                'approval_probability': round(lr_prob[1] * 100, 2),
                'decision': 'Approved' if lr_pred == 1 else 'Rejected'
            },
            'random_forest': {
                'approval_probability': round(rf_prob[1] * 100, 2),
                'decision': 'Approved' if rf_pred == 1 else 'Rejected'
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
