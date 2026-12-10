# Women Financial Independence Predictor

A web app that predicts whether a woman is likely to be **financially independent** or **financially vulnerable**, based on her age, education, work and family details. It is built with Python, scikit-learn and Streamlit.

> This is an educational project. The predictions reflect patterns in historical census data and should not be used for real financial or policy decisions about people.

## Features

- Simple form for entering a person's details
- Prediction with a confidence score
- Chart showing which factors the model relies on most
- "What-if" slider that shows how the result changes with different weekly working hours

## Screenshots

**Home page**

<img src="screenshots/home.png" alt="Home page with the respondent information form" width="800">

**Result: Financially Independent**

<img src="screenshots/result_independent.png" alt="Prediction result showing Financially Independent with a confidence score" width="800">

**Result: Financially Vulnerable**

<img src="screenshots/result_vulnerable.png" alt="Prediction result showing Financially Vulnerable with a confidence score" width="800">

**Feature importance and what-if slider**

<img src="screenshots/explanation_and_what_if.png" alt="Feature importance chart and the hours per week what-if slider" width="800">

## How to run

You need Python 3 and Git.

```bash
git clone https://github.com/VijethSKulal/women-financial-independence-predictor-.git
cd women-financial-independence-predictor-
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

The model was saved with scikit-learn 1.6.1. If it fails to load or shows a version warning, run `pip install scikit-learn==1.6.1`.

## How to use

1. Fill in the form.
2. Click **Predict Income Likelihood**.
3. Read the result and its confidence score.
4. Open **Why this prediction?** to see the feature importance chart.
5. Move the **Hours Per Week** slider to try other values.

## Model

| | |
|---|---|
| Algorithm | Random Forest (300 trees, maximum depth 20) |
| Class balancing | SMOTE and balanced class weights |
| Training data | UCI Adult Census Income dataset, female subset |
| Output | Financially Independent or Financially Vulnerable |

**Inputs:** age, education, marital status, relationship, occupation, hours worked per week and capital gain. The education level is also converted to a number from 1 to 16.

The feature importance chart describes the model as a whole. It does not explain an individual prediction.

## Project structure

```
├── app.py                 # Streamlit web app
├── financial_model.pkl    # trained Random Forest model
├── label_encoders.pkl     # encoders for the text inputs
├── model_columns.pkl      # order of the model's input columns
├── requirements.txt       # Python packages
└── screenshots/           # images used in this README
```
