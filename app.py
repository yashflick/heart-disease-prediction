
import streamlit as st
import pandas as pd
import joblib

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Heart Disease Assessment",
    page_icon="♥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==================================================
# LOAD MODEL FILES
# ==================================================

@st.cache_resource
def load_model_files():
    model = joblib.load("logisticregression.pkl")
    scaler = joblib.load("scaler.pkl")
    expected_columns = joblib.load("model_columns.pkl")

    return model, scaler, expected_columns


try:
    model, scaler, expected_columns = load_model_files()
except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()


# ==================================================
# DARK THEME CSS
# ==================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #0b1120;
    color: #e2e8f0;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1120px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Header */
.header {
    background: linear-gradient(135deg, #151f33, #101a2b);
    border: 1px solid #25334b;
    border-radius: 14px;
    padding: 32px;
    margin-bottom: 28px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.18);
}

.header-label {
    color: #38bdf8;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.header h1 {
    color: #f1f5f9;
    font-size: 32px;
    font-weight: 700;
    letter-spacing: -0.8px;
    margin: 0;
}

.header p {
    color: #94a3b8;
    font-size: 14px;
    margin-top: 10px;
    margin-bottom: 0;
}

/* Section headings */
.section-heading {
    color: #e2e8f0;
    font-size: 19px;
    font-weight: 650;
    margin-top: 20px;
    margin-bottom: 5px;
}

.section-description {
    color: #8493a9;
    font-size: 13px;
    margin-bottom: 20px;
}

/* Form */
div[data-testid="stForm"] {
    background: #111c2e;
    border: 1px solid #26364e;
    border-radius: 14px;
    padding: 26px;
}

/* Labels */
.stApp label {
    color: #cbd5e1 !important;
}

/* Input fields */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background-color: #17243a !important;
    border: 1px solid #33445f !important;
    border-radius: 8px !important;
    color: #f1f5f9 !important;
}

div[data-baseweb="input"] input {
    color: #f1f5f9 !important;
}

div[data-baseweb="select"] * {
    color: #f1f5f9 !important;
}

div[data-baseweb="select"] svg {
    fill: #94a3b8 !important;
}

/* Dropdown */
div[data-baseweb="popover"],
div[data-baseweb="menu"] {
    background: #17243a !important;
}

/* Input focus */
div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 1px #38bdf8 !important;
}

/* Buttons */
.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: #087e8b;
    color: #ffffff;
    border: 1px solid #1195a1;
    border-radius: 8px;
    min-height: 44px;
    font-weight: 650;
    transition: 0.2s ease;
}

.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #0b9aa5;
    border-color: #38bdf8;
    color: #ffffff;
}

/* Divider */
hr {
    border-color: #26364e !important;
}

/* Result panel */
.result-panel {
    background: #111c2e;
    border: 1px solid #26364e;
    border-radius: 14px;
    padding: 25px;
    margin-top: 25px;
}

.result-label {
    color: #38bdf8;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.8px;
    text-transform: uppercase;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #111c2e;
    border: 1px solid #26364e;
    padding: 17px;
    border-radius: 10px;
}

div[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

div[data-testid="stMetricValue"] {
    color: #f1f5f9 !important;
}

/* Progress bars */
div[data-testid="stProgress"] > div {
    background: #25344b;
    border-radius: 20px;
}

div[data-testid="stProgress"] div[role="progressbar"] {
    background: #16a6a6;
    border-radius: 20px;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Expanders */
div[data-testid="stExpander"] {
    background: #111c2e;
    border: 1px solid #26364e;
    border-radius: 10px;
}

/* Captions */
.stCaption {
    color: #8493a9 !important;
}

/* Disclaimer */
.disclaimer {
    background: #111c2e;
    border: 1px solid #34445c;
    border-left: 3px solid #0e9aa7;
    border-radius: 8px;
    padding: 16px;
    color: #9aabc0;
    font-size: 12px;
    line-height: 1.7;
    margin-top: 28px;
}

.disclaimer strong {
    color: #e2e8f0;
}

/* Footer */
.footer {
    color: #64748b;
    text-align: center;
    font-size: 12px;
    margin-top: 35px;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 7px;
}

::-webkit-scrollbar-track {
    background: #0b1120;
}

::-webkit-scrollbar-thumb {
    background: #33445f;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class="header">
    <div class="header-label">HEALTH ANALYTICS / ML SYSTEM</div>
    <h1>Heart Disease Assessment</h1>
    <p>
        Enter patient information to generate a prediction report.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# PATIENT INPUT FORM
# ==================================================

with st.form("patient_form"):

    st.markdown(
        '<div class="section-heading">Patient Information</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Basic demographic information'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age (years)",
            min_value=18,
            max_value=100,
            value=40
        )

    with col2:
        sex = st.selectbox("Sex", ["M", "F"])

    with col3:
        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "TA", "ASY"]
        )

    # Clinical measurements

    st.markdown(
        '<div class="section-heading">Clinical Measurements</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Blood pressure, cholesterol and heart rate'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=0,
            max_value=250,
            value=120
        )

    with col2:
        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            min_value=0,
            max_value=700,
            value=200
        )

    with col3:
        max_hr = st.number_input(
            "Maximum Heart Rate",
            min_value=0,
            max_value=250,
            value=150
        )

    col1, col2 = st.columns(2)

    with col1:
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col2:
        resting_ecg = st.selectbox(
            "Resting ECG",
            ["Normal", "ST", "LVH"]
        )

    # Exercise and ECG indicators

    st.markdown(
        '<div class="section-heading">Exercise & ECG Indicators</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Additional cardiac indicators'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            ["N", "Y"]
        )

    with col2:
        oldpeak = st.number_input(
            "Oldpeak",
            min_value=-3.0,
            max_value=10.0,
            value=0.0,
            step=0.1
        )

    with col3:
        st_slope = st.selectbox(
            "ST Slope",
            ["Up", "Flat", "Down"]
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "Generate Prediction",
        use_container_width=True
    )


# ==================================================
# PREDICTION
# ==================================================

if submitted:

    if resting_bp == 0 or cholesterol == 0 or max_hr == 0:
        st.error("Please enter valid clinical measurements.")
        st.stop()

    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
        "ExerciseAngina_" + exercise_angina: 1,
        "ST_Slope_" + st_slope: 1
    }

    # Arrange features in the exact training order

    input_df = pd.DataFrame(
        [[raw_input.get(col, 0) for col in expected_columns]],
        columns=expected_columns
    )

    try:

        # Check feature compatibility

        if input_df.shape[1] != scaler.n_features_in_:
            raise ValueError(
                "Input and scaler feature counts do not match."
            )

        if hasattr(model, "n_features_in_"):
            if input_df.shape[1] != model.n_features_in_:
                raise ValueError(
                    "Input and model feature counts do not match."
                )

        # Scale input

        scaled_input = scaler.transform(input_df)

        # Generate prediction

        prediction = model.predict(scaled_input)[0]
        probabilities = model.predict_proba(scaled_input)[0]

        classes = list(model.classes_)

        probability_0 = probabilities[classes.index(0)] * 100
        probability_1 = probabilities[classes.index(1)] * 100

        # Display prediction report

        st.markdown(
            '<div class="result-panel">'
            '<div class="result-label">PREDICTION REPORT</div>'
            '</div>',
            unsafe_allow_html=True
        )

        if prediction == 1:
            st.error("Heart disease predicted by the model")
        else:
            st.success("No heart disease predicted by the model")

        st.markdown("### Prediction Probabilities")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Class 0 — No Heart Disease",
                f"{probability_0:.2f}%"
            )
            st.progress(float(probability_0 / 100))

        with col2:
            st.metric(
                "Class 1 — Heart Disease",
                f"{probability_1:.2f}%"
            )
            st.progress(float(probability_1 / 100))

        with st.expander("View model information"):

            st.write(
                f"Input feature count: {input_df.shape[1]}"
            )

            st.write(
                f"Scaler feature count: {scaler.n_features_in_}"
            )

            st.write(
                f"Model feature count: {model.n_features_in_}"
            )

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# ==================================================
# DISCLAIMER & FOOTER
# ==================================================

st.markdown("""

<div class="footer">
    Heart Disease Assessment · Machine Learning Project
</div>
""", unsafe_allow_html=True)
