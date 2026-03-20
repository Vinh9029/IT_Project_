# =====================================================================
# MODULE: CHATBOT ENGINE
# Select adaptive questions based on baseline & severity level
# =====================================================================

import random
from config.questions import CONVERSATION_QUESTIONS


class ChatbotEngine:
    """
    Intelligent chatbot engine để select adaptive questions.
    Dùng severity level và chat history để choose questions.
    """
    
    def __init__(self):
        """Initialize chatbot engine."""
        self.conversation_questions = CONVERSATION_QUESTIONS
        self.session_state = {
            'asked_questions': set(),  # Track questions đã hỏi
            'turn_count': 0,
            'severity_level': None,
            'baseline_profile': None
        }
    
    def set_session_context(self, severity_level, baseline_profile):
        """
        Set up session context với baseline profile & severity.
        Gọi sau khi user complete questionnaire.
        
        Args:
            severity_level (int): 0-3 (Normal, Mild, Moderate, Severe)
            baseline_profile (dict): Output từ calculate_baseline_profile()
        """
        self.session_state['severity_level'] = severity_level
        self.session_state['baseline_profile'] = baseline_profile
        self.session_state['turn_count'] = 0
        self.session_state['asked_questions'] = set()
    
    def get_next_question(self, detected_label=None):
        """
        Select next question dựa trên severity level & history.
        Tránh repeat questions đã hỏi.
        
        Args:
            detected_label (str, optional): Label detected từ previous turns
                                          (nếu có thì bias questions theo label)
        
        Returns:
            dict: {
                'question': str,
                'options': list,
                'turn': int (1-based),
                'severity': str
            }
        """
        severity_level = self.session_state['severity_level']
        if severity_level is None:
            raise ValueError(
                "Session context not set. Call set_session_context() first."
            )
        
        # Map numeric level to string label
        severity_map = {0: 'normal', 1: 'mild', 2: 'moderate', 3: 'severe'}
        severity_label = severity_map[severity_level]
        
        # Determine which condition to ask about (primary issue from baseline)
        primary_issue = self.session_state['baseline_profile'].get('primary_issue', 'Depression')
        condition = 'Depression' if primary_issue == 'Depression' else 'Anxiety'
        
        # Get available questions cho condition & severity
        if condition in self.conversation_questions:
            available_qs = self.conversation_questions[condition].get(severity_label, [])
        else:
            available_qs = []
        
        if not available_qs:
            # Fallback: use normal severity questions
            available_qs = self.conversation_questions.get(condition, {}).get('normal', [])
        
        # Filter out already asked questions
        unasked_qs = [
            q for q in available_qs
            if q not in self.session_state['asked_questions']
        ]
        
        # If all questions asked, reset và start over
        if not unasked_qs:
            self.session_state['asked_questions'] = set()
            unasked_qs = available_qs
        
        # Select random question từ unasked ones
        if unasked_qs:
            selected_question = random.choice(unasked_qs)
        else:
            selected_question = "How are you feeling today?"
        
        # Track selected question
        self.session_state['asked_questions'].add(selected_question)
        self.session_state['turn_count'] += 1
        
        return {
            'question': selected_question,
            'turn': self.session_state['turn_count'],
            'severity': severity_label,
            'condition': condition,
            'is_last_turn': self.session_state['turn_count'] >= 3  # Assume 3 turns max
        }
    
    def get_opening_message(self):
        """
        Get opening message dựa trên baseline severity.
        
        Returns:
            str: Opening message
        """
        severity_level = self.session_state['severity_level']
        primary_issue = self.session_state['baseline_profile'].get('primary_issue', 'condition')
        
        opening_messages = {
            0: f"Great! Your baseline assessment shows you're in a good place. "
               f"Let's chat a bit more to understand your {primary_issue.lower()} better.",
            1: f"Thank you for your answers. I can see you're experiencing some mild {primary_issue.lower()} symptoms. "
               f"Let's explore this further through our conversation.",
            2: f"I appreciate your honesty. Your answers suggest moderate {primary_issue.lower()} concerns. "
               f"Let's talk through what you've been experiencing.",
            3: f"Thank you for sharing. Your responses indicate significant {primary_issue.lower()} challenges. "
               f"I'm here to listen and understand your situation better."
        }
        
        return opening_messages.get(severity_level, "Let's continue our conversation.")
    
    def get_closing_message(self, detected_label=None):
        """
        Get closing message dựa trên detected label.
        
        Args:
            detected_label (str, optional): Label detected từ BERT
        
        Returns:
            str: Closing message
        """
        severity_level = self.session_state['severity_level']
        
        closing_messages = {
            0: "Thank you for sharing! Based on our conversation, "
               "remember to maintain healthy habits and reach out if you need support.",
            1: "I appreciate you opening up. Consider exploring some self-care strategies "
               "and don't hesitate to talk to a professional if things get harder.",
            2: "Thank you for this conversation. Your experiences are valid and important. "
               "I'd recommend speaking with a mental health professional who can provide personalized support.",
            3: "I'm glad you shared with me. The symptoms you're describing are significant, "
               "and I strongly encourage you to reach out to a mental health professional or crisis line. "
               "Your well-being matters."
        }
        
        return closing_messages.get(severity_level, "Thank you for sharing with me.")
    
    def get_crisis_resources(self):
        """
        Return crisis resources cho users with severe symptoms.
        
        Returns:
            dict: Crisis resources
        """
        from config.questions import CRISIS_RESOURCES
        return CRISIS_RESOURCES
    
    def should_show_crisis_resources(self):
        """
        Check nếu should show crisis resources.
        
        Returns:
            bool: True nếu severity = Severe hoặc High Risk
        """
        severity_level = self.session_state['severity_level']
        risk_level = self.session_state['baseline_profile'].get('risk_level', 'Low')
        
        return severity_level >= 3 or risk_level in ['High', 'Critical']
    
    def reset_session(self):
        """Reset session state."""
        self.session_state = {
            'asked_questions': set(),
            'turn_count': 0,
            'severity_level': None,
            'baseline_profile': None
        }
    
    def get_session_summary(self):
        """
        Get summary của current session.
        
        Returns:
            dict: Session summary
        """
        return {
            'turn_count': self.session_state['turn_count'],
            'severity_level': self.session_state['severity_level'],
            'questions_asked': list(self.session_state['asked_questions']),
            'total_questions_asked': len(self.session_state['asked_questions']),
        }


# Example usage (for testing)
if __name__ == "__main__":
    from src.assessment_scoring import calculate_baseline_profile
    
    # Create engine instance
    engine = ChatbotEngine()
    
    # Simulate user baseline profile
    phq9_answers = [1, 1, 1, 0, 0, 0, 0, 0, 0]  # Score: 3 (Normal)
    gad7_answers = [0, 0, 0, 0, 0, 0, 0]        # Score: 0 (Normal)
    
    baseline_profile = calculate_baseline_profile(phq9_answers, gad7_answers)
    severity_level = baseline_profile['baseline_level_numeric']
    
    print("=" * 60)
    print("CHATBOT ENGINE TEST")
    print("=" * 60)
    print(f"Baseline: {baseline_profile['overall_baseline_level']}")
    print(f"Primary Issue: {baseline_profile['primary_issue']}\n")
    
    # Initialize chatbot with baseline
    engine.set_session_context(severity_level, baseline_profile)
    
    # Show opening message
    print("Opening Message:")
    print(engine.get_opening_message())
    print()
    
    # Simulate conversation turns
    print("-" * 60)
    for turn in range(1, 4):
        question_data = engine.get_next_question()
        print(f"\nTurn {turn}: {question_data['question']}")
        print(f"  Severity: {question_data['severity']}")
        print(f"  Is Last Turn: {question_data['is_last_turn']}")
    
    # Show closing message
    print("\n" + "-" * 60)
    print("\nClosing Message:")
    print(engine.get_closing_message())
    
    # Check if should show crisis resources
    if engine.should_show_crisis_resources():
        print("\n⚠️  Should show crisis resources!")
        resources = engine.get_crisis_resources()
        print(f"Hotline: {resources['hotline']}")
