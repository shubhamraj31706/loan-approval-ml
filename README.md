# AI Loan Predictor

A premium, enterprise-grade AI-powered Loan Approval Prediction system. This application provides a comprehensive single-page dashboard to evaluate loan applications instantly using advanced machine learning models.

## Features
- **Dual AI Engines**: Utilizes both Logistic Regression and Random Forest Ensemble models.
- **Instant Consensus**: Calculates an overall confidence score and final verdict (Approved/Rejected).
- **Single-Page Dashboard**: A fully responsive, compact, no-scroll interface.
- **Built-in Interactive Tutorial**: Explains the logic behind the models directly on the interface.
- **Dynamic Training Pipeline**: Automatically fetches a real-world dataset to train and serialize the models locally.

## Getting Started

### Prerequisites
- Python 3.8+

### Installation
1. Clone the repository:
```bash
git clone https://github.com/Ak10604/AI_loan_predictor.git
cd AI_loan_predictor
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Train the models (if `models/` directory is missing):
```bash
python model_builder.py
```

4. Run the Flask application:
```bash
python app.py
```

5. Open your browser and navigate to `http://127.0.0.1:5000`.

## Architecture
- **Backend**: Flask, Pandas, Scikit-Learn
- **Frontend**: HTML5, CSS3 (Custom Variables, Flexbox/Grid), Vanilla JS
- **Models**: `LogisticRegression`, `RandomForestClassifier`
