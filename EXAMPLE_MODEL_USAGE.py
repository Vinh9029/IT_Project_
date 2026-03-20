# =====================================================================
# EXAMPLE: HOW TO USE MODELS IN APP.PY
# Kết hợp questionnaire + chatbot + models
# =====================================================================

"""
USAGE EXAMPLE IN app.py OR PHASE 3-4

# At the top of app.py (after imports):
from src import (
    get_severity_level,
    calculate_baseline_profile,
    ChatbotEngine,
    get_ensemble_predictor,
    MENTAL_HEALTH_LABELS
)

# ===== PHASE 1: QUESTIONNAIRE =====
# (Người dùng trả lời 16 câu hỏi)

phq9_answers = [1, 2, 1, 0, 2, 1, 0, 1, 2]  # 9 scores (0-3 each)
gad7_answers = [2, 1, 2, 1, 0, 1, 2]         # 7 scores (0-3 each)

baseline_profile = calculate_baseline_profile(phq9_answers, gad7_answers)
baseline_severity = baseline_profile['baseline_level_numeric']  # 0-3

# ===== PHASE 2: CHATBOT CONVERSATION =====
# (Bot hỏi 2-3 follow-up questions, user trả lời)

user_messages = [
    "I haven't been able to sleep well for weeks",
    "Yes, I'm having anxiety at work",
    "I just feel overwhelmed and can't focus"
]

combined_text = " ".join(user_messages)  # Ghép tất cả text

# ===== PHASE 3: PREDICT WITH ENSEMBLE =====

try:
    # Initialize ensemble predictor (loads all 3 models)
    predictor = get_ensemble_predictor()
    
    # Option 1: Predict từ BERT model only (text-based)
    result = predictor.predict_from_text_only(combined_text)
    
    # Option 2: Full ensemble (nếu có features từ TF-IDF)
    # result = predictor.predict(
    #     text_features=vectorized_features,  # From TF-IDF
    #     user_text=combined_text,
    #     baseline_severity=baseline_severity,
    #     aggregation='weighted'
    # )
    
    # ===== DISPLAY RESULTS =====
    final_label = result['final_label']
    final_label_name = result['final_label_name']
    confidence = result['confidence']
    
    print(f"🎯 Predicted Label: {final_label_name}")
    print(f"   Confidence: {confidence:.2%}")
    print(f"   Baseline Severity: {baseline_severity}")
    print(f"   Models Used: {result['num_models_used']}")
    
    # Show individual model predictions
    print("\n-- Model Details --")
    for model_name, pred in result['model_predictions'].items():
        print(f"{model_name}: {pred['label_name']} ({pred['confidence']:.2%})")
    
except Exception as e:
    print(f"❌ Prediction failed: {e}")
    print("   Make sure models are at D:\\IT_Project_\\models\\")
    print("   And requirements.txt is installed")
"""

# =====================================================================
# COMPLETE STREAMLIT COMPONENT EXAMPLE
# =====================================================================

import streamlit as st
from src import get_ensemble_predictor, MENTAL_HEALTH_LABELS

def render_results_phase():
    """
    PHASE 3-4: Display results with model predictions.
    
    This would go in app.py as a new phase after chatbot.
    """
    
    st.markdown("# 🧠 Your Mental Health Assessment Results")
    st.markdown("---")
    
    # Simulate user data (from previous phases)
    baseline_severity = st.session_state.get('baseline_severity', 2)
    user_text = " ".join(st.session_state.get('user_messages', []))
    
    if not user_text:
        st.warning("⚠️  No conversation data. Please complete questionnaire & chatbot first.")
        return
    
    # Predict with ensemble
    with st.spinner("🤖 Analyzing your responses using 3 ML models..."):
        try:
            predictor = get_ensemble_predictor()
            result = predictor.predict_from_text_only(user_text)
            
            # Display main result
            final_label = result['final_label_name']
            confidence = result['confidence']
            
            st.success(f"### 🎯 Primary Assessment: **{final_label}**")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Confidence", f"{confidence:.1%}")
            with col2:
                st.metric("Models Used", result['num_models_used'])
            with col3:
                st.metric("Baseline Severity", 
                         ["Normal", "Mild", "Moderate", "Severe"][baseline_severity])
            
            # Show model breakdown
            st.markdown("### 📊 Model Predictions Breakdown")
            
            for model_name, pred in result['model_predictions'].items():
                with st.expander(f"**{model_name.upper()}** → {pred['label_name']}"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Predicted Label", pred['label_name'])
                    with col2:
                        st.metric("Confidence", f"{pred['confidence']:.1%}")
            
            # Recommendations based on result
            st.markdown("### 💡 Recommendations")
            recommendations = get_recommendations(final_label, confidence)
            for rec in recommendations:
                st.info(rec)
            
            # Save results (optional)
            if st.button("💾 Save Assessment Results"):
                st.success("✅ Results saved successfully!")
        
        except Exception as e:
            st.error(f"❌ Prediction failed: {e}")
            st.error("Make sure models are installed and configured properly")
            st.error(f"Models path: D:\\IT_Project_\\models\\")


def get_recommendations(label_name, confidence):
    """Get recommendations based on predicted label."""
    
    recommendations_map = {
        "Stress Management": [
            "✅ Try relaxation techniques like deep breathing",
            "✅ Engage in regular physical exercise",
            "✅ Practice mindfulness meditation",
            "💡 Consult a stress management counselor if needed"
        ],
        "Sleep Disorders": [
            "✅ Maintain a consistent sleep schedule",
            "✅ Avoid caffeine and screens before bed",
            "✅ Create a comfortable sleeping environment",
            "💡 Consider consulting a sleep specialist"
        ],
        "Anxiety Disorders": [
            "✅ Practice cognitive behavioral therapy (CBT) techniques",
            "✅ Try grounding exercises when feeling anxious",
            "✅ Limit caffeine intake",
            "💡 Professional mental health support is recommended"
        ],
        "PTSD": [
            "🚨 PTSD requires professional intervention",
            "💡 Consider trauma-focused therapy (TF-CBT or EMDR)",
            "💡 Seek support from PTSD specialist",
            "📞 Crisis hotline available 24/7"
        ],
        "Depression": [
            "🚨 Depression requires professional support",
            "💡 Consider therapy and/or medication",
            "✅ Stay socially connected",
            "📞 Reach out to mental health professional immediately"
        ],
        "OCD": [
            "🚨 OCD treatment is specialized",
            "💡 Exposure and Response Prevention (ERP) therapy recommended",
            "💡 Cognitive-behavioral therapy is effective",
            "📞 Consult OCD specialist"
        ],
        "Bipolar Disorder": [
            "🚨 Bipolar disorder requires specialized treatment",
            "💡 Medication management is essential",
            "💡 Regular therapy and mood tracking",
            "📞 Psychiatrist consultation is critical"
        ]
    }
    
    # Increase urgency if high confidence severe condition
    recs = recommendations_map.get(label_name, ["Consult a mental health professional"])
    
    if confidence > 0.8 and label_name in ["PTSD", "Depression", "Bipolar Disorder"]:
        recs = ["🚨 **URGENT**: " + recs[0]] + recs[1:]
    
    return recs


if __name__ == "__main__":
    # Test model loading
    print("Testing ensemble predictor...")
    try:
        predictor = get_ensemble_predictor()
        print(f"✅ Status: {predictor.model_status}")
        
        # Test prediction
        test_text = "I'm feeling very depressed and having trouble sleeping"
        result = predictor.predict_from_text_only(test_text)
        print(f"\n✅ Prediction Test:")
        print(f"   Text: {test_text}")
        print(f"   Label: {result['final_label_name']}")
        print(f"   Confidence: {result['confidence']:.2%}")
    
    except Exception as e:
        print(f"❌ Error: {e}")
