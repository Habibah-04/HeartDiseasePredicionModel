import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Optional Gemini integration
try:
    from google import genai
except ImportError:
    genai = None

# Gemini API configuration
api_key = st.secrets.get(
    "GEMINI_API_KEY",
    os.getenv("GEMINI_API_KEY")
)

client = None

if genai and api_key:
    client = genai.Client(api_key=api_key)

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CardioAI | Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


# =========================================================
# LIGHT THEME — WHITE BACKGROUND / BLACK TEXT / BLUE ACCENTS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #F5F7FB;
    color: #111827;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1350px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E5E7EB;
}

[data-testid="stSidebar"] * {
    color: #111827;
}

/* Headings and text */
h1, h2, h3, h4, h5, h6 {
    color: #111827 !important;
    font-weight: 800 !important;
}

p, label {
    color: #1F2937;
}

[data-testid="stCaptionContainer"] {
    color: #64748B !important;
}

/* Hero section */
.hero {
    padding: 35px;
    border-radius: 22px;
    background: linear-gradient(120deg, #FFFFFF, #EEF4FF);
    border: 1px solid #D8E3F5;
    margin-bottom: 25px;
    box-shadow: 0 8px 28px rgba(15, 23, 42, 0.07);
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    color: #111827;
    margin-bottom: 8px;
}

.hero-subtitle {
    color: #374151;
    font-size: 15px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
}

[data-testid="stMetricLabel"] {
    color: #475569 !important;
}

[data-testid="stMetricValue"] {
    color: #111827 !important;
}

/* Buttons */
.stButton > button {
    background: #2457A6;
    color: #FFFFFF !important;
    border: 1px solid #2457A6;
    border-radius: 11px;
    padding: 12px 20px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #173F7A;
    border-color: #173F7A;
    box-shadow: 0 5px 16px rgba(36, 87, 166, 0.20);
    transform: translateY(-1px);
}

/* Input fields */
.stNumberInput input,
.stTextInput input,
.stTextArea textarea,
[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    color: #111827 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
}

/* Tabs */
[data-testid="stTabs"] button {
    color: #374151;
    font-weight: 600;
}

[data-testid="stTabs"] button[aria-selected="true"] {
    color: #2457A6;
}

/* Dividers */
hr {
    border-color: #E2E8F0;
}

/* Tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #FFFFFF;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    padding: 25px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data
def load_dataset():
    file_path = BASE_DIR / "heart.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            "heart.csv not found. Keep it in the same folder as app.py."
        )

    data = pd.read_csv(file_path)

    required_columns = [
        "age", "gender", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalachh", "exang",
        "oldpeak", "slope", "ca", "thal", "target"
    ]

    missing = [c for c in required_columns if c not in data.columns]

    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    data = data[required_columns].dropna()

    return data


try:
    df = load_dataset()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()


# =========================================================
# MODEL TRAINING
# =========================================================

FEATURES = [
    "age", "gender", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalachh", "exang",
    "oldpeak", "slope", "ca", "thal"
]


@st.cache_resource
def train_models(data):

    X = data[FEATURES]
    y = data["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42
        )
    }

    models["Logistic Regression"].fit(
        X_train_scaled, y_train
    )

    models["Decision Tree"].fit(X_train, y_train)
    models["Random Forest"].fit(X_train, y_train)

    results = []

    for name, model in models.items():

        if name == "Logistic Regression":
            predictions = model.predict(X_test_scaled)
        else:
            predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        results.append({
            "Model": name,
            "Accuracy": accuracy
        })

    results_df = pd.DataFrame(results).sort_values(
        "Accuracy", ascending=False
    )

    return models, scaler, results_df


try:
    models, scaler, model_result = train_models(df)
except Exception as e:
    st.error(f"Model training error: {e}")
    st.stop()


best_model_name = model_result.iloc[0]["Model"]
best_accuracy = model_result.iloc[0]["Accuracy"]


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## ❤️ CardioAI")

    st.caption("INTELLIGENT HEALTH ANALYTICS")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Heart Prediction",
            "Data Analytics",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### ML MODEL STATUS")
    st.success("Models trained successfully")

    st.markdown("### TECHNOLOGY")
    st.caption("Python • Streamlit • Scikit-learn")
    st.caption("Pandas • Matplotlib • Gemini AI")

    st.divider()

    st.caption("CardioAI | Academic ML Project")


# =========================================================
# REUSABLE CHART STYLE — LIGHT THEME
# =========================================================

MAROON = "#A52D50"
BLUE = "#2457A6"
WHITE = "#FFFFFF"
MUTED = "#374151"


def style_chart(ax):

    ax.set_facecolor("#FFFFFF")

    ax.tick_params(
        colors=MUTED,
        labelsize=9
    )

    ax.xaxis.label.set_color("#111827")
    ax.yaxis.label.set_color("#111827")
    ax.title.set_color("#111827")

    for spine in ax.spines.values():
        spine.set_color("#CBD5E1")

    ax.grid(
        axis="y",
        alpha=0.25,
        color="#94A3B8"
    )


def show_chart(fig):

    fig.patch.set_facecolor("#FFFFFF")

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)
    
# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">❤️ CardioAI</div>
        <div class="hero-subtitle">
            Intelligent Heart Disease Prediction & Health Analytics
            <br>
            Machine Learning powered insights for cardiovascular
            health data exploration.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Dashboard Overview")

    total_records = len(df)
    disease_count = int((df["target"] == 1).sum())
    healthy_count = int((df["target"] == 0).sum())

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Total Records", f"{total_records:,}")

    with c2:
        st.metric("Disease Class", f"{disease_count:,}")

    with c3:
        st.metric("Healthy Class", f"{healthy_count:,}")

    with c4:
        st.metric("Best Model Accuracy", f"{best_accuracy*100:.2f}%")

    st.markdown("---")

    left, right = st.columns([1.2, 1])

    with left:

        st.markdown("### ❤️ Heart Disease Distribution")

        fig, ax = plt.subplots(figsize=(6, 3.5))

        counts = df["target"].value_counts().reindex(
            [0, 1], fill_value=0
        )

        ax.bar(
            ["Healthy", "Disease"],
            counts.values,
            color=[BLUE, MAROON],
            width=0.55
        )

        ax.set_ylabel("Number of Records")
        style_chart(ax)

        show_chart(fig)

    with right:

        st.markdown("### 🏆 Model Performance")

        fig, ax = plt.subplots(figsize=(6, 3.5))

        ordered = model_result.sort_values("Accuracy")

        ax.barh(
            ordered["Model"],
            ordered["Accuracy"] * 100,
            color=[BLUE, MAROON, "#754B9A"]
        )

        ax.set_xlabel("Accuracy (%)")
        ax.set_xlim(0, 100)
        style_chart(ax)

        show_chart(fig)

    st.markdown("### Best Performing Algorithm")

    st.success(f"🏆 {best_model_name}")

    st.info(
        f"Test-set accuracy: {best_accuracy*100:.2f}%. "
        "This is an evaluation metric, not an individual patient's "
        "probability of having heart disease."
    )

    st.markdown("### Quick Navigation")

    st.write(
        "Use the sidebar to explore heart disease prediction, "
        "dataset analytics and project information."
    )


# =========================================================
# HEART DISEASE PREDICTION
# =========================================================

elif page == "Heart Prediction":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">Heart Disease Prediction</div>
        <div class="hero-subtitle">
            Enter the clinical parameters to generate an
            ML-based classification.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.warning(
        "Educational demonstration only. This model is not a "
        "medical diagnostic tool. Never use its result to rule out "
        "heart disease or delay medical care."
    )

    st.markdown("### 👤 Patient Information")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("#### Basic Information")

        age = st.number_input(
            "Age (years)", 18, 100, 45
        )

        gender = st.selectbox(
            "Gender",
            [0, 1],
            format_func=lambda x: "Female" if x == 0 else "Male"
        )

        cp = st.selectbox(
            "Chest Pain Type",
            [0, 1, 2, 3],
            format_func=lambda x: [
                "Typical Angina",
                "Atypical Angina",
                "Non-Anginal Pain",
                "Asymptomatic"
            ][x]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            80, 250, 120
        )

        chol = st.number_input(
            "Cholesterol (mg/dl)",
            100, 600, 200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        restecg = st.selectbox(
            "Resting ECG",
            [0, 1, 2],
            format_func=lambda x: [
                "Normal",
                "ST-T Wave Abnormality",
                "Left Ventricular Hypertrophy"
            ][x]
        )

    with c2:

        st.markdown("#### Cardiovascular Parameters")

        thalachh = st.number_input(
            "Maximum Heart Rate",
            60, 220, 150
        )

        exang = st.selectbox(
            "Exercise-Induced Angina",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        oldpeak = st.number_input(
            "Old Peak",
            0.0, 10.0, 1.0, step=0.1
        )

        slope = st.selectbox(
            "ST Segment Slope",
            [0, 1, 2],
            format_func=lambda x: [
                "Upsloping", "Flat", "Downsloping"
            ][x]
        )

        ca = st.selectbox(
            "Major Vessels",
            [0, 1, 2, 3, 4]
        )

        thal = st.selectbox(
            "Thalassemia",
            [0, 1, 2, 3],
            format_func=lambda x: [
                "Normal",
                "Fixed Defect",
                "Reversible Defect",
                "Unknown"
            ][x]
        )

    st.divider()

    if st.button(
        "❤️  ANALYZE HEART HEALTH",
        use_container_width=True
    ):

        patient = pd.DataFrame([{
            "age": age,
            "gender": gender,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalachh": thalachh,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }], columns=FEATURES)

        if best_model_name == "Logistic Regression":

            prediction = models[best_model_name].predict(
                scaler.transform(patient)
            )[0]

        else:

            prediction = models[best_model_name].predict(
                patient
            )[0]

        st.session_state["prediction"] = int(prediction)
        st.session_state["patient"] = patient

        if hasattr(models[best_model_name], "predict_proba"):

            if best_model_name == "Logistic Regression":
                scores = models[best_model_name].predict_proba(
                    scaler.transform(patient)
                )[0]
            else:
                scores = models[best_model_name].predict_proba(
                    patient
                )[0]

            classes = list(models[best_model_name].classes_)
            st.session_state["class_scores"] = dict(
                zip(classes, scores)
            )

        else:
            st.session_state["class_scores"] = {}

    if "prediction" in st.session_state:

        result = st.session_state["prediction"]

        st.markdown("---")
        st.markdown("## Prediction Result")

        if result == 1:

            st.error(
                "⚠️ The model classified this record as "
                "the heart disease class."
            )

        else:

            st.success(
                "The model classified this record as "
                "the healthy class."
            )

        scores = st.session_state.get("class_scores", {})

        if scores:

            disease_score = scores.get(1, None)

            if disease_score is not None:

                st.metric(
                    "Model Score for Disease Class",
                    f"{disease_score*100:.2f}%"
                )

                st.caption(
                    "This is the model's estimated class probability, "
                    "not a clinically validated measure of personal risk."
                )

        st.markdown("### AI Health Information")

        st.caption(
            "Optional Gemini-generated educational information. "
            "It is not a medical diagnosis or treatment recommendation. "
            "If enabled, the entered health parameters are sent to "
            "Google Gemini."
        )

        if st.button("Generate AI Health Information"):

            api_key = os.getenv("GEMINI_API_KEY")

            if not api_key or genai is None:

                st.warning(
                    "Gemini is not configured. Add GEMINI_API_KEY "
                    "to your local .env file to enable this feature."
                )

            else:

                try:

                    client = genai.Client(api_key=api_key)

                    prompt = f"""
                    Provide general educational cardiovascular
                    health information based on these model inputs.

                    Do not diagnose the person, claim to be a doctor,
                    prescribe medication, or suggest that the model
                    result confirms or excludes disease.

                    Model classification:
                    {"Disease class" if result == 1 else "Healthy class"}

                    Age: {age}
                    Gender code: {gender}
                    Chest pain code: {cp}
                    Blood pressure: {trestbps}
                    Cholesterol: {chol}
                    Fasting blood sugar code: {fbs}
                    ECG code: {restecg}
                    Maximum heart rate: {thalachh}
                    Exercise-induced angina code: {exang}
                    Old peak: {oldpeak}
                    Slope: {slope}
                    Major vessels: {ca}
                    Thalassemia code: {thal}

                    Provide:
                    1. What this ML classification means.
                    2. General heart-health information.
                    3. Healthy lifestyle practices.
                    4. Why professional medical evaluation matters.

                    Keep the answer under 200 words.
                    """

                    with st.spinner(
                        "Generating educational information..."
                    ):

                        response = client.models.generate_content(
                            model="gemini-flash-latest",
                            contents=prompt
                        )

                    st.markdown(response.text)

                except Exception as e:

                    st.warning(
                        "AI service is currently unavailable. "
                        "Please check your API key and connection."
                    )

                    st.caption(str(e))

        if result == 1:

            st.info(
                "Please arrange a medical evaluation with a qualified "
                "healthcare professional. If you have chest pain, "
                "severe breathlessness, fainting or other emergency "
                "symptoms, seek urgent medical care."
            )

        else:

            st.info(
                "A healthy-class prediction does not rule out heart "
                "disease. Continue appropriate preventive care and "
                "consult a healthcare professional when needed."
            )


# =========================================================
# DATA ANALYTICS
# =========================================================

elif page == "Data Analytics":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">Data Analytics</div>
        <div class="hero-subtitle">
            Explore patterns, relationships and distributions
            in the heart disease dataset.
        </div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs([
        "Distribution",
        "Relationships",
        "Correlation Heatmap"
    ])

    with tab1:

        c1, c2 = st.columns(2)

        with c1:

            st.markdown("### Age Distribution")

            fig, ax = plt.subplots(figsize=(6, 4))

            ax.hist(
                df["age"],
                bins=20,
                color=MAROON,
                edgecolor=WHITE,
                alpha=0.9
            )

            ax.set_xlabel("Age")
            ax.set_ylabel("Frequency")
            style_chart(ax)

            show_chart(fig)

        with c2:

            st.markdown("### Cholesterol Distribution")

            fig, ax = plt.subplots(figsize=(6, 4))

            ax.hist(
                df["chol"],
                bins=20,
                color=BLUE,
                edgecolor=WHITE,
                alpha=0.9
            )

            ax.set_xlabel("Cholesterol")
            ax.set_ylabel("Frequency")
            style_chart(ax)

            show_chart(fig)

        c3, c4 = st.columns(2)

        with c3:

            st.markdown("### Gender Distribution")

            gender_counts = df["gender"].value_counts().sort_index()

            fig, ax = plt.subplots(figsize=(6, 4))

            ax.bar(
                ["Female" if x == 0 else "Male"
                 for x in gender_counts.index],
                gender_counts.values,
                color=[BLUE, MAROON][:len(gender_counts)]
            )

            ax.set_ylabel("Records")
            style_chart(ax)

            show_chart(fig)

        with c4:

            st.markdown("### Disease Distribution")

            counts = df["target"].value_counts().reindex(
                [0, 1], fill_value=0
            )

            fig, ax = plt.subplots(figsize=(6, 4))

            ax.bar(
                ["Healthy", "Disease"],
                counts.values,
                color=[BLUE, MAROON]
            )

            ax.set_ylabel("Records")
            style_chart(ax)

            show_chart(fig)

    with tab2:

        c1, c2 = st.columns(2)

        with c1:

            st.markdown("### Age vs Cholesterol")

            fig, ax = plt.subplots(figsize=(6, 4))

            ax.scatter(
                df["age"],
                df["chol"],
                c=df["age"],
                cmap="cool",
                alpha=0.7,
                s=22
            )

            ax.set_xlabel("Age")
            ax.set_ylabel("Cholesterol")
            style_chart(ax)

            show_chart(fig)

        with c2:

            st.markdown("### Blood Pressure vs Heart Rate")

            fig, ax = plt.subplots(figsize=(6, 4))

            ax.scatter(
                df["trestbps"],
                df["thalachh"],
                c=df["trestbps"],
                cmap="ocean",
                alpha=0.7,
                s=22
            )

            ax.set_xlabel("Resting Blood Pressure")
            ax.set_ylabel("Maximum Heart Rate")
            style_chart(ax)

            show_chart(fig)


    with tab3:

        st.markdown("### Feature Correlation Heatmap")

        fig, ax = plt.subplots(figsize=(11, 7))

        sns.heatmap(
            df.corr(numeric_only=True),
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            linewidths=0.4,
            linecolor="#CBD5E1",
            ax=ax,
            annot_kws={"size": 8}
        )

        ax.tick_params(colors="#111827")
        ax.set_facecolor("#FFFFFF")
        fig.patch.set_facecolor("#FFFFFF")

        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)

        show_chart(fig)

    st.markdown("### Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# ABOUT PROJECT
# =========================================================

elif page == "About Project":
    st.markdown("""
    <div class="hero">
        <div class="hero-title">About CardioAI</div>
        <div class="hero-subtitle">
            Machine Learning Based Heart Disease Prediction System
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Overview")

    st.write("""
    CardioAI is a machine learning application designed to
    demonstrate how cardiovascular health-related dataset
    attributes can be used for binary classification.

    It combines multiple classification algorithms, data
    visualization and optional generative AI educational
    information in one interactive Streamlit dashboard.
    """)

    st.markdown("### Machine Learning Algorithms")

    for name in model_result["Model"]:

        st.write(f"• {name}")

    st.markdown("### Model Comparison")

    st.dataframe(
        model_result.style.format({
            "Accuracy": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Technology Stack")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.info("🐍 Python\n\nCore programming language")

    with c2:
        st.info("🤖 Scikit-learn\n\nMachine learning")

    with c3:
        st.info("📊 Streamlit\n\nInteractive dashboard")

    st.caption(
        "Disclaimer: This project is for academic and educational "
        "demonstration. It is not intended for clinical use."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    ❤️ CardioAI | Heart Disease Prediction & Analytics
    <br><br>
    Built with Python • Machine Learning • Streamlit
    <br>
    Educational project — Not a substitute for professional medical advice.
</div>
""", unsafe_allow_html=True)
