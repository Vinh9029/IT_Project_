# =====================================================================
# CONFIG PACKAGE: Application Configuration
# =====================================================================

__version__ = "1.0.0"

# Import configuration for easy access
from config.constants import (
    STAGE_QUESTIONNAIRE,
    STAGE_CHATBOT,
    STAGE_RESULTS,
    STAGE_TREATMENT,
    PHQ9_THRESHOLDS,
    GAD7_THRESHOLDS,
    SEVERITY_LEVELS,
    COLORS,
    RECOMMENDATIONS,
    SEVERITY_MESSAGES,
    MODEL_PATHS,
    NUM_CONVERSATION_TURNS,
    SENTIMENT_THRESHOLDS,
)

from config.questions import (
    ANSWER_OPTIONS,
    PHQ9_QUESTIONS,
    GAD7_QUESTIONS,
    CONVERSATION_QUESTIONS,
    HIGH_RISK_QUESTIONS,
    MENTAL_HEALTH_LABELS,
    CRISIS_RESOURCES,
)

__all__ = [
    # Stages
    'STAGE_QUESTIONNAIRE',
    'STAGE_CHATBOT',
    'STAGE_RESULTS',
    'STAGE_TREATMENT',
    # Thresholds and configs
    'PHQ9_THRESHOLDS',
    'GAD7_THRESHOLDS',
    'SEVERITY_LEVELS',
    'COLORS',
    'RECOMMENDATIONS',
    'SEVERITY_MESSAGES',
    'MODEL_PATHS',
    'NUM_CONVERSATION_TURNS',
    'SENTIMENT_THRESHOLDS',
    # Questions and labels
    'ANSWER_OPTIONS',
    'PHQ9_QUESTIONS',
    'GAD7_QUESTIONS',
    'CONVERSATION_QUESTIONS',
    'HIGH_RISK_QUESTIONS',
    'MENTAL_HEALTH_LABELS',
    'CRISIS_RESOURCES',
]
