import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

def build_models():
    print("Fetching dataset...")
    # Fetching real loan prediction dataset from a public github repo
    url = "https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/train.csv"
    try:
        data = pd.read_csv(url)
    except Exception as e:
        print("Failed to download. Falling back to simple synthetic real-like data.")
        # fallback if network fails
        data = pd.DataFrame({
            'Gender': ['Male', 'Female', 'Male', 'Male', 'Female'] * 20,
            'Married': ['Yes', 'No', 'Yes', 'Yes', 'No'] * 20,
            'Dependents': ['0', '1', '2', '3+', '0'] * 20,
            'Education': ['Graduate', 'Not Graduate', 'Graduate', 'Graduate', 'Graduate'] * 20,
            'Self_Employed': ['No', 'Yes', 'No', 'No', 'No'] * 20,
            'ApplicantIncome': np.random.randint(2000, 10000, 100),
            'CoapplicantIncome': np.random.randint(0, 5000, 100),
            'LoanAmount': np.random.randint(50, 300, 100),
            'Loan_Amount_Term': [360, 180, 360, 360, 180] * 20,
            'Credit_History': [1.0, 1.0, 0.0, 1.0, 1.0] * 20,
            'Property_Area': ['Urban', 'Rural', 'Semiurban', 'Urban', 'Rural'] * 20,
            'Loan_Status': ['Y', 'Y', 'N', 'Y', 'N'] * 20
        })

    print("Data loaded. Shape:", data.shape)

    # Drop Loan_ID if exists
    if 'Loan_ID' in data.columns:
        data = data.drop('Loan_ID', axis=1)

    # Handle Missing Values
    data['Gender'] = data['Gender'].fillna(data['Gender'].mode()[0])
    data['Married'] = data['Married'].fillna(data['Married'].mode()[0])
    data['Dependents'] = data['Dependents'].fillna(data['Dependents'].mode()[0])
    data['Self_Employed'] = data['Self_Employed'].fillna(data['Self_Employed'].mode()[0])
    data['LoanAmount'] = data['LoanAmount'].fillna(data['LoanAmount'].median())
    data['Loan_Amount_Term'] = data['Loan_Amount_Term'].fillna(data['Loan_Amount_Term'].mode()[0])
    data['Credit_History'] = data['Credit_History'].fillna(data['Credit_History'].mode()[0])

    # Convert 3+ to 3 in Dependents
    data['Dependents'] = data['Dependents'].replace('3+', '3')
    data['Dependents'] = data['Dependents'].astype(int)

    # Encode categorical variables
    categorical_columns = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']
    le = LabelEncoder()
    for col in categorical_columns:
        data[col] = le.fit_transform(data[col])

    # Features and Target
    X = data.drop('Loan_Status', axis=1)
    y = data['Loan_Status']

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale the numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    # We don't necessarily need to transform test set if we are just saving the model, but it's good practice.

    # Train Logistic Regression
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(random_state=42)
    lr_model.fit(X_train_scaled, y_train)

    # Train Random Forest
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)

    # Save models
    os.makedirs('models', exist_ok=True)
    joblib.dump(lr_model, 'models/logistic_model.pkl')
    joblib.dump(rf_model, 'models/rf_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    
    # Save the feature columns to ensure we align them in the web app
    feature_cols = list(X.columns)
    joblib.dump(feature_cols, 'models/feature_cols.pkl')
    
    print("Models trained and saved successfully in 'models/' directory.")
    print("Features expected:", feature_cols)

if __name__ == "__main__":
    build_models()
