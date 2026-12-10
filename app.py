import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Women Financial Independence Predictor",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# EDUCATION NUM MAP
# -----------------------------
education_num_map = {
    "Preschool": 1,
    "1st-4th": 2,
    "5th-6th": 3,
    "7th-8th": 4,
    "9th": 5,
    "10th": 6,
    "11th": 7,
    "12th": 8,
    "HS-grad": 9,
    "Some-college": 10,
    "Assoc-voc": 11,
    "Assoc-acdm": 12,
    "Bachelors": 13,
    "Masters": 14,
    "Prof-school": 15,
    "Doctorate": 16
}

# -----------------------------
# LOAD MODEL (cached + safe)
# -----------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("financial_model.pkl")
    label_encoders = joblib.load("label_encoders.pkl")
    model_columns = joblib.load("model_columns.pkl")
    return model, label_encoders, model_columns

try:
    model, label_encoders, model_columns = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    load_error = str(e)

# -----------------------------
# CSS
# -----------------------------
st.markdown("""
<style>

/* Page */
.stApp{
    background-color:#f4f7fc;
}

/* Header */
.header{
    background:linear-gradient(135deg,#2563eb,#7c3aed);
    padding:30px;
    border-radius:20px;
    text-align:center;
    color:white;
    margin-bottom:25px;
    box-shadow:0px 8px 20px rgba(0,0,0,0.15);
}

.header h1,
.header h4{
    color:white !important;
}

/* Section Title */
.section-title{
    font-size:32px;
    font-weight:700;
    color:#0f172a !important;
    margin-bottom:25px;
}

/* Labels */
.stNumberInput label p,
.stSelectbox label p,
.stSlider label p{
    color:black !important;
    font-weight:700 !important;
}

/* Number Inputs */
.stNumberInput input{
    background-color:#1f2937 !important;
    color:white !important;
    border:1px solid #374151 !important;
    border-radius:10px !important;
    -webkit-text-fill-color:white !important;
}

/* +/- Buttons */
.stNumberInput button{
    background-color:#1f2937 !important;
    color:white !important;
}

/* Dropdowns */
.stSelectbox div[data-baseweb="select"] > div{
    background-color:#1f2937 !important;
    color:white !important;
    border:1px solid #374151 !important;
    border-radius:10px !important;
}

.stSelectbox span{
    color:white !important;
}

/* Button */
.stButton > button{
    width:100%;
    height:55px;
    border:none;
    border-radius:12px;
    background:linear-gradient(
        135deg,
        #2563eb,
        #7c3aed
    );
    color:white !important;
    font-size:18px;
    font-weight:bold;
}

/* Success Card */
.success-card{
    background:#ecfdf5;
    border-left:8px solid #22c55e;
    padding:20px;
    border-radius:12px;
    margin-top:15px;
}

.success-card h2{
    color:#14532d !important;
}

.success-card p{
    color:#065f46 !important;
}

.success-card b{
    color:#14532d !important;
}

/* Error Card */
.error-card{
    background:#fef2f2;
    border-left:8px solid #ef4444;
    padding:20px;
    border-radius:12px;
    margin-top:15px;
}

.error-card h2{
    color:#991b1b !important;
}

.error-card p{
    color:#7f1d1d !important;
}

.error-card b{
    color:#991b1b !important;
}

/* Info / disclaimer card */
.disclaimer-card{
    background:#eff6ff;
    border-left:8px solid #3b82f6;
    padding:14px 18px;
    border-radius:12px;
    margin-bottom:20px;
    font-size:14px;
    color:#1e3a8a !important;
}

/* Confidence bar container */
.confidence-wrap{
    margin-top:10px;
}

/* Force readable dark text for general markdown content
   (headers, paragraphs) outside the colored cards above */
.stMarkdown h2,
.stMarkdown h3,
.stMarkdown h4,
.stMarkdown p,
.stMarkdown li{
    color:#0f172a !important;
}

/* Expander header label + body text */
.streamlit-expanderHeader,
.streamlit-expanderHeader p,
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] div{
    color:#0f172a !important;
}

/* st.write text */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li{
    color:#0f172a !important;
}

/* Keep text white on the gradient header and button
   (more specific than the dark text rules above) */
.stMarkdown .header h1,
.stMarkdown .header h4,
.stButton button [data-testid="stMarkdownContainer"] p{
    color:white !important;
}

/* st.info box text */
[data-testid="stAlert"] p{
    color:#0f172a !important;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# HEADER
# -----------------------------
st.markdown("""
<div class="header">
    <h1>Women Financial Independence Predictor</h1>
    <h4>Predicting Financial Independence Using Machine Learning</h4>
</div>
""", unsafe_allow_html=True)

# -----------------------------
# STOP IF MODEL FAILED TO LOAD
# -----------------------------
if not artifacts_loaded:
    st.markdown(f"""
    <div class='error-card'>
        <h2>⚠️ Model Failed to Load</h2>
        <p>
        The app couldn't load required files (financial_model.pkl, label_encoders.pkl,
        model_columns.pkl). Make sure they are present in the app directory.
        </p>
        <p><i>Error: {load_error}</i></p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# -----------------------------
# FORM
# -----------------------------
st.markdown("""
<div class='section-title'>
Respondent Information
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=17,
        max_value=100,
        value=30
    )

    hours_per_week = st.number_input(
        "Hours Per Week",
        min_value=1,
        max_value=100,
        value=40
    )

    capital_gain = st.number_input(
        "Capital Gain",
        min_value=0,
        max_value=100000,
        value=0
    )

    education = st.selectbox(
        "Education",
        [
            "Preschool",
            "1st-4th",
            "5th-6th",
            "7th-8th",
            "9th",
            "10th",
            "11th",
            "12th",
            "HS-grad",
            "Some-college",
            "Assoc-voc",
            "Assoc-acdm",
            "Bachelors",
            "Masters",
            "Prof-school",
            "Doctorate"
        ]
    )

with col2:

    marital_status = st.selectbox(
        "Marital Status",
        label_encoders["marital.status"].classes_
    )

    occupation = st.selectbox(
        "Occupation",
        label_encoders["occupation"].classes_
    )

    # Filter out relationship categories that are not meaningfully
    # represented in the female-respondent training population
    # (e.g. "Husband" is a near-zero-frequency / non-applicable category
    # for this model's target group).
    relationship_options = [
        r for r in label_encoders["relationship"].classes_
        if r not in ["Husband"]
    ]

    relationship = st.selectbox(
        "Relationship",
        relationship_options
    )

predict_btn = st.button("Predict Income Likelihood")

# -----------------------------
# HELPER: build input row + predict
# -----------------------------
def build_input_row(age_v, marital_v, education_v, relationship_v, capital_gain_v, hours_v, occupation_v):
    education_encoded = label_encoders["education"].transform([education_v])[0]
    marital_encoded = label_encoders["marital.status"].transform([marital_v])[0]
    occupation_encoded = label_encoders["occupation"].transform([occupation_v])[0]
    relationship_encoded = label_encoders["relationship"].transform([relationship_v])[0]

    row = pd.DataFrame([{
        "age": age_v,
        "marital.status": marital_encoded,
        "education.num": education_num_map[education_v],
        "relationship": relationship_encoded,
        "education": education_encoded,
        "capital.gain": capital_gain_v,
        "hours.per.week": hours_v,
        "occupation": occupation_encoded
    }])

    return row[model_columns]

# -----------------------------
# PREDICTION (button click stores result in session_state)
# -----------------------------
if predict_btn:

    with st.spinner("Running prediction..."):
        input_df = build_input_row(
            age, marital_status, education, relationship,
            capital_gain, hours_per_week, occupation
        )

        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        confidence = max(probabilities) * 100

    # Store everything needed to redraw results + what-if slider
    # across future reruns (e.g. when the slider below moves).
    st.session_state["result"] = dict(
        prediction=int(prediction),
        confidence=float(confidence),
        age=age,
        marital_status=marital_status,
        education=education,
        relationship=relationship,
        capital_gain=capital_gain,
        hours_per_week=hours_per_week,
        occupation=occupation
    )

# -----------------------------
# RENDER RESULT (reads from session_state, survives reruns)
# -----------------------------
if "result" in st.session_state:

    r = st.session_state["result"]

    st.markdown("## Prediction Result")

    if r["prediction"] == 0:
        st.markdown(f"""
        <div class='success-card'>
            <h2>Financially Independent</h2>
            <p>
            Based on the provided information,
            the model predicts that the respondent
            is financially independent.
            </p>
            <p><b>Confidence:</b> {r['confidence']:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class='error-card'>
            <h2>Financially Vulnerable</h2>
            <p>
            Based on the provided information,
            the model predicts that the respondent
            may be financially vulnerable.
            </p>
            <p><b>Confidence:</b> {r['confidence']:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='confidence-wrap'>", unsafe_allow_html=True)
    st.progress(int(r["confidence"]))
    st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------
    # WHY THIS PREDICTION (feature importance)
    # -----------------------------
    with st.expander("🔍 Why this prediction? (Model feature importance)"):
        importance_df = pd.DataFrame({
            "Feature": model_columns,
            "Importance": model.feature_importances_
        }).sort_values(by="Importance", ascending=False)

        st.write(
            "These weights show which factors the model relies on most heavily "
            "across **all** predictions (not specific to your inputs above)."
        )
        st.bar_chart(importance_df.set_index("Feature"))

    # -----------------------------
    # WHAT-IF: hours per week slider
    # -----------------------------
    st.markdown("### 🔁 What-If: Adjust Hours Per Week")
    st.write("See how the predicted income likelihood changes if hours worked per week change.")

    whatif_hours = st.slider(
        "Try different Hours Per Week",
        min_value=1,
        max_value=100,
        value=int(r["hours_per_week"]),
        key="whatif_hours_slider"
    )

    whatif_df = build_input_row(
        r["age"], r["marital_status"], r["education"], r["relationship"],
        r["capital_gain"], whatif_hours, r["occupation"]
    )
    whatif_proba = model.predict_proba(whatif_df)[0]
    whatif_pred = model.predict(whatif_df)[0]
    whatif_confidence = max(whatif_proba) * 100

    label = "Financially Independent" if whatif_pred == 0 else "Financially Vulnerable"
    st.info(f"At **{whatif_hours} hrs/week** → **{label}** (confidence: {whatif_confidence:.1f}%)")

# -----------------------------
# SIDEBAR: MODEL INFO
# -----------------------------
with st.sidebar:
    st.markdown("### ℹ️ Model Info")
    st.write("**Algorithm:** Random Forest (SMOTE-balanced)")
    st.write("**Training data:** UCI Adult Census Income dataset, female subset")
    st.write("**Target:** Financially Independent vs Financially Vulnerable")
    st.write(
        "This is an educational/demo model. Predictions reflect historical "
        "patterns in census data and should not be used for real financial "
        "or policy decisions about individuals."
    )