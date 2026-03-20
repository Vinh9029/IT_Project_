# =====================================================================
# MODULE: APPLICATION CONSTANTS
# =====================================================================

# ===== SESSION STATE STAGES =====
STAGE_QUESTIONNAIRE = "QUESTIONNAIRE"
STAGE_CHATBOT = "CHATBOT"
STAGE_RESULTS = "RESULTS"
STAGE_TREATMENT = "TREATMENT"

# ===== ASSESSMENT CONSTANTS =====
PHQ9_MAX_SCORE = 27
GAD7_MAX_SCORE = 21

# Severity thresholds for PHQ-9
PHQ9_THRESHOLDS = {
    "Normal": (0, 4),
    "Mild": (5, 9),
    "Moderate": (10, 14),
    "Severe": (15, 27)
}

# Severity thresholds for GAD-7
GAD7_THRESHOLDS = {
    "Normal": (0, 4),
    "Mild": (5, 9),
    "Moderate": (10, 14),
    "Severe": (15, 21)
}

# Severity level mapping (numeric)
SEVERITY_LEVELS = {
    "Normal": 0,
    "Mild": 1,
    "Moderate": 2,
    "Severe": 3
}

SEVERITY_REVERSE = {v: k for k, v in SEVERITY_LEVELS.items()}

# ===== CHATBOT CONSTANTS =====
NUM_CONVERSATION_TURNS = 3  # Number of Q&A turns (user wants 2-3, we'll do 3)
CONVERSATION_QUESTIONS_PER_TURN = 1

# ===== SENTIMENT ANALYSIS =====
SENTIMENT_SCALE = {
    "Very Negative": -1.0,
    "Negative": -0.5,
    "Neutral": 0.0,
    "Positive": 0.5,
    "Very Positive": 1.0
}

# Thresholds for sentiment classification
SENTIMENT_THRESHOLDS = {
    "very_negative": (-1.0, -0.6),
    "negative": (-0.6, -0.2),
    "neutral": (-0.2, 0.2),
    "positive": (0.2, 0.6),
    "very_positive": (0.6, 1.0)
}

# ===== MODEL PATHS =====
MODEL_NAME = "bert-base-uncased"
BERT_MODEL_PATH = "data/bert_model"
TFIDF_PATH = "data/tfidf_vectorizer.pkl"
SVD_PATH = "data/svd_transformer.pkl"
SCALER_PATH = "data/standard_scaler.pkl"

# ===== TRAINED MODELS PATHS (từ Kaggle) =====
# Models are loaded from D:\IT_Project_\models\ (or d:\IT_Project_\models\ on Windows)
MODELS_BASE_PATH = "models"  # Relative to project root
SVM_MODEL_PATH = f"{MODELS_BASE_PATH}/svm/svm_model_full.pkl"
LSTM_MODEL_PATH = f"{MODELS_BASE_PATH}/lstm/lstm_model_full.pt"
BERT_TRAINED_MODEL_PATH = f"{MODELS_BASE_PATH}/bert"

# 7 Mental Health Classifications (Output Labels)
MENTAL_HEALTH_LABELS = {
    0: "Stress Management",
    1: "Sleep Disorders",
    2: "Anxiety Disorders",
    3: "PTSD",
    4: "Depression",
    5: "OCD",
    6: "Bipolar Disorder"
}

# ===== DATABASE CONSTANTS =====
SUPABASE_URL = None  # Will load from environment
SUPABASE_KEY = None  # Will load from environment

# ===== UI CONSTANTS =====
PAGE_ICON = "🧠"
PAGE_TITLE = "Mental Health Assessment & Support"
LAYOUT = "wide"
INITIAL_SIDEBAR_STATE = "expanded"

# Color scheme
COLORS = {
    "primary": "#1f77b4",
    "success": "#2ca02c",
    "warning": "#ff7f0e",
    "danger": "#d62728",
    "info": "#17a2b8",
    "normal": "#90EE90",      # Light green
    "mild": "#FFD700",         # Gold
    "moderate": "#FFA500",     # Orange
    "severe": "#DC143C"        # Crimson
}

# Severity-based messages
SEVERITY_MESSAGES = {
    "Normal": "✅ Your assessment shows normal mental health status. Keep maintaining good habits!",
    "Mild": "⚠️ You're experiencing mild symptoms. Consider practicing self-care techniques.",
    "Moderate": "⚠️⚠️ You're experiencing moderate symptoms. Professional support is recommended.",
    "Severe": "🚨 You're experiencing severe symptoms. Please reach out to a mental health professional immediately.",
}

# ===== RECOMMENDATION MESSAGES =====
RECOMMENDATIONS = {
    "Normal": [
        "✅ Continue your current healthy practices",
        "💪 Maintain regular exercise and social activities",
        "😴 Keep a healthy sleep routine",
        "🧘 Practice mindfulness or meditation for prevention"
    ],
    "Mild": [
        "✨ Try journaling to process your thoughts",
        "🚶 Increase physical activity - walks, yoga, or sports",
        "🗣️ Talk to friends, family, or a counselor",
        "📚 Learn relaxation techniques - breathing exercises, progressive muscle relaxation"
    ],
    "Moderate": [
        "🏥 Consider consulting a mental health professional (therapist, counselor, psychiatrist)",
        "💊 Ask doctor about potential treatment options",
        "🧠 Start cognitive behavioral therapy (CBT) or similar evidence-based therapy",
        "🤝 Connect with support groups for your specific condition"
    ],
    "Severe": [
        "🚨 URGENT: Contact a mental health professional immediately",
        "📞 Call a crisis hotline if in immediate danger",
        "🏥 Consider seeking inpatient treatment if recommended",
        "🆘 Reach out to emergency services if you're at risk"
    ]
}

# ===== TIMEOUT SETTINGS =====
SESSION_TIMEOUT_MINUTES = 30
INACTIVITY_WARNING_MINUTES = 25

# ===== METADATA =====
APP_VERSION = "1.0.0"
LAST_UPDATED = "2024-03-18"
DISCLAIMER = """
⚠️ **MEDICAL DISCLAIMER:**
This application provides AI-assisted assessments and is NOT a replacement for professional medical diagnosis or treatment. 
The results are based on self-reported information and machine learning models, which may not be 100% accurate.

Always consult with qualified mental health professionals for proper diagnosis and treatment.
If you're in crisis or having thoughts of self-harm, please contact emergency services immediately.
"""
