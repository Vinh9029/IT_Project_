# =====================================================================
# MODULE: SENTIMENT ANALYZER
# Analyze emotions and sentiment scores from text messages
# =====================================================================

try:
    from transformers import pipeline
except ImportError:
    raise ImportError("transformers not installed. Run: pip install transformers")

try:
    from textblob import TextBlob
except ImportError:
    print("⚠️  textblob not installed. Some features disabled.")
    TextBlob = None

try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    # Download required NLTK data (first time only)
    try:
        nltk.data.find('sentiment/vader_lexicon')
    except LookupError:
        nltk.download('vader_lexicon', quiet=True)
except ImportError:
    raise ImportError("nltk not installed. Run: pip install nltk")

import numpy as np


# Emotion keywords mapping
EMOTION_KEYWORDS = {
    'sad': ['sad', 'depressed', 'unhappy', 'miserable', 'grief', 'sorrowful', 'melancholy'],
    'anxious': ['anxious', 'nervous', 'worried', 'panic', 'fear', 'scared', 'afraid'],
    'angry': ['angry', 'furious', 'rage', 'irritated', 'annoyed', 'mad', 'upset'],
    'stressed': ['stressed', 'overwhelmed', 'pressure', 'tense', 'strain', 'burden'],
    'hopeful': ['hopeful', 'optimistic', 'confident', 'positive', 'good', 'better'],
    'peaceful': ['peaceful', 'calm', 'relaxed', 'serene', 'tranquil', 'comfortable'],
    'confused': ['confused', 'lost', 'uncertain', 'puzzled', 'disoriented'],
}


class SentimentAnalyzer:
    """
    Analyze sentiment scores and emotions from text messages.
    Support multiple backends: VADER, TextBlob, TransformerPipeline
    """
    
    def __init__(self, backend='vader'):
        """
        Initialize sentiment analyzer.
        
        Args:
            backend (str): 'vader' (default), 'textblob', 'transformer'
                          - vader: Fast NLTK-based (best for short messages)
                          - textblob: Simple polarity/subjectivity
                          - transformer: Deep learning (slower but accurate)
        """
        self.backend = backend
        
        if backend == 'vader':
            self.analyzer = SentimentIntensityAnalyzer()
            print("✅ Using VADER sentiment analyzer")
        
        elif backend == 'transformer':
            print("⏳ Loading transformer-based sentiment model...")
            try:
                self.classifier = pipeline(
                    "sentiment-analysis",
                    model="distilbert-base-uncased-finetuned-sst-2-english"
                )
                print("✅ Transformer sentiment analyzer loaded")
            except Exception as e:
                print(f"⚠️  Failed to load transformer: {e}")
                self.backend = 'vader'
                self.analyzer = SentimentIntensityAnalyzer()
        
        elif backend == 'textblob':
            if TextBlob is None:
                raise ImportError("textblob required for this backend")
            print("✅ Using TextBlob sentiment analyzer")
        
        else:
            raise ValueError(f"Unknown backend: {backend}")
    
    def analyze_message(self, text, return_emotions=True):
        """
        Analyze sentiment của 1 message.
        
        Args:
            text (str): Message text để analyze
            return_emotions (bool): Có trả về emotion tags không
        
        Returns:
            dict: {
                'sentiment_score': float (-1.0 to 1.0),
                    -1.0 = very negative
                     0.0 = neutral
                    +1.0 = very positive
                'sentiment_label': 'negative', 'neutral', 'positive',
                'confidence': float (0.0-1.0),
                'emotions': list nếu return_emotions=True,
                'raw_scores': dict chứa detailed scores
            }
        """
        if not text or not isinstance(text, str):
            return {
                'sentiment_score': 0.0,
                'sentiment_label': 'neutral',
                'confidence': 0.0,
                'emotions': [],
                'raw_scores': {}
            }
        
        result = {}
        
        # Get sentiment scores dựa theo backend
        if self.backend == 'vader':
            scores = self.analyzer.polarity_scores(text)
            # VADER returns: {'neg': 0.0, 'neu': 0.8, 'pos': 0.2, 'compound': -0.1271}
            # compound: -1 (most negative) to 1 (most positive)
            sentiment_score = scores['compound']  # -1.0 to 1.0
            confidence = max(scores['neg'], scores['neu'], scores['pos'])
            raw_scores = scores
        
        elif self.backend == 'transformer':
            prediction = self.classifier(text, truncation=True)[0]
            # Output: {'label': 'POSITIVE'/'NEGATIVE', 'score': 0.98}
            label = prediction['label'].lower()
            confidence = prediction['score']
            sentiment_score = confidence if label == 'positive' else -confidence
            raw_scores = prediction
        
        elif self.backend == 'textblob':
            blob = TextBlob(text)
            # polarity: -1.0 (negative) to 1.0 (positive)
            # subjectivity: 0.0 (objective) to 1.0 (subjective)
            sentiment_score = blob.sentiment.polarity
            confidence = blob.sentiment.subjectivity
            raw_scores = {
                'polarity': sentiment_score,
                'subjectivity': confidence
            }
        
        # Convert score to sentiment label
        if sentiment_score > 0.1:
            sentiment_label = 'positive'
        elif sentiment_score < -0.1:
            sentiment_label = 'negative'
        else:
            sentiment_label = 'neutral'
        
        result.update({
            'sentiment_score': float(sentiment_score),
            'sentiment_label': sentiment_label,
            'confidence': float(confidence),
            'raw_scores': raw_scores,
        })
        
        # Extract emotions if requested
        if return_emotions:
            emotions = self.extract_emotions(text)
            result['emotions'] = emotions
        else:
            result['emotions'] = []
        
        return result
    
    def extract_emotions(self, text):
        """
        Extract emotion keywords từ text.
        
        Args:
            text (str): Input text
        
        Returns:
            list: Danh sách emotions found ví dụ ['sad', 'anxious']
        """
        text_lower = text.lower()
        emotions_found = []
        
        for emotion, keywords in EMOTION_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text_lower:
                    if emotion not in emotions_found:
                        emotions_found.append(emotion)
                    break
        
        return emotions_found
    
    def analyze_chat_history(self, chat_messages):
        """
        Analyze sentiment của toàn bộ chat history.
        
        Args:
            chat_messages (list): Danh sách messages từ user
        
        Returns:
            dict: {
                'messages_analysis': list of individual analyses,
                'average_sentiment': float,
                'overall_sentiment_label': str,
                'dominant_emotions': list,
                'message_count': int
            }
        """
        if not chat_messages:
            return {
                'messages_analysis': [],
                'average_sentiment': 0.0,
                'overall_sentiment_label': 'neutral',
                'dominant_emotions': [],
                'message_count': 0
            }
        
        messages_analysis = []
        all_emotions = []
        sentiment_scores = []
        
        for msg in chat_messages:
            analysis = self.analyze_message(msg, return_emotions=True)
            messages_analysis.append(analysis)
            sentiment_scores.append(analysis['sentiment_score'])
            all_emotions.extend(analysis['emotions'])
        
        # Calculate aggregates
        average_sentiment = np.mean(sentiment_scores) if sentiment_scores else 0.0
        
        # Determine overall label
        if average_sentiment > 0.1:
            overall_label = 'positive'
        elif average_sentiment < -0.1:
            overall_label = 'negative'
        else:
            overall_label = 'neutral'
        
        # Find dominant emotions
        emotion_counts = {}
        for emotion in all_emotions:
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        dominant_emotions = sorted(
            emotion_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )
        dominant_emotions = [emotion for emotion, count in dominant_emotions[:3]]
        
        return {
            'messages_analysis': messages_analysis,
            'average_sentiment': float(average_sentiment),
            'overall_sentiment_label': overall_label,
            'dominant_emotions': dominant_emotions,
            'message_count': len(chat_messages),
            'all_emotions': emotion_counts
        }


# Example usage (for testing)
if __name__ == "__main__":
    analyzer = SentimentAnalyzer(backend='vader')
    
    # Test single message
    test_messages = [
        "I'm feeling really sad and depressed lately",
        "Everything is going great! I'm so happy",
        "I'm worried and anxious about everything"
    ]
    
    print("=" * 60)
    print("SINGLE MESSAGE ANALYSIS")
    print("=" * 60)
    for msg in test_messages:
        result = analyzer.analyze_message(msg)
        print(f"\nMessage: {msg}")
        print(f"  Sentiment: {result['sentiment_label']} ({result['sentiment_score']:.2f})")
        print(f"  Emotions: {result['emotions']}")
    
    # Test chat history
    print("\n" + "=" * 60)
    print("CHAT HISTORY ANALYSIS")
    print("=" * 60)
    history_analysis = analyzer.analyze_chat_history(test_messages)
    print(f"Total messages: {history_analysis['message_count']}")
    print(f"Average sentiment: {history_analysis['average_sentiment']:.2f}")
    print(f"Overall sentiment: {history_analysis['overall_sentiment_label']}")
    print(f"Dominant emotions: {history_analysis['dominant_emotions']}")
