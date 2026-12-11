
# Heart Disease Prediction System

An end-to-end machine learning application that predicts the
presence of heart disease based on selected patient health
parameters.

The application uses a trained Logistic Regression model and
provides an interactive interface built with Streamlit.

## Live Demo
Heart Disease Prediction – Live Demo
https://yashflick-heart-disease-prediction.streamlit.app/

## Project Overview

This project explores the application of machine learning
to a binary classification problem using clinical and
demographic features.

Users can enter patient parameters such as age, cholesterol,
resting blood pressure, maximum heart rate and ECG-related
indicators to generate a model prediction.

## Features

- Interactive patient input form
- Data preprocessing and categorical encoding
- Feature standardization
- Logistic Regression classification
- Prediction probabilities for both classes
- Dark-themed Streamlit interface
- Model and preprocessing artifact integration

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Matplotlib
- Seaborn

## Machine Learning Workflow

1. Data collection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis
4. Categorical feature encoding
5. Train-test splitting
6. Feature standardization
7. Model training and comparison
8. Model evaluation
9. Model serialization
10. Streamlit application development



## Model Information

The application uses a Logistic Regression classifier
trained on a heart disease dataset.

The model predicts two classes:

- Class 0: No heart disease
- Class 1: Heart disease

The trained model, scaler and expected feature columns
are stored as serialized Joblib files.

## Limitations

- The model is trained on a limited dataset.
- Predictions may not generalize to other populations.
- Predicted probabilities are not clinically validated.
- The application is intended for educational and
  demonstration purposes only.

## Disclaimer

This project is an educational machine learning
demonstration and is NOT a medical diagnostic tool.

Its predictions must not be used to diagnose,
prevent or treat any medical condition.

Always consult a qualified healthcare professional
for medical advice.

## Author

Yash Sharma
GitHub - yashflick
