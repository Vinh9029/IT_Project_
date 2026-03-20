# =====================================================================
# MODULE: BERT MODEL INFERENCE
# Load pre-trained BERT model and predict 7 mental health labels
# =====================================================================

import pickle
from pathlib import Path
import numpy as np

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except ImportError:
    raise ImportError(
        "transformers or torch not installed. "
        "Run: pip install transformers torch"
    )

# Define the 7 mental health labels
# MUST match the training dataset labels exactly
# From Kaggle training log: {'anxiety': 0, 'bipolar': 1, 'depression': 2, 'normal': 3, 'personality disorder': 4, 'stress': 5, 'suicidal': 6}
MENTAL_HEALTH_LABELS = {
    0: "Anxiety",
    1: "Bipolar",
    2: "Depression",
    3: "Normal",
    4: "Personality Disorder",
    5: "Stress",
    6: "Suicidal"
}


class BertLabelPredictor:
    """
    BERT-based predictor for 7-label mental health classification.
    Dùng để phân loại text thành một trong 7 nhãn tâm lý.
    """
    
    def __init__(self, model_path=None, device=None):
        """
        Initialize BERT model và tokenizer.
        
        Args:
            model_path (str): Đường dẫn tới thư mục chứa BERT model
                             Default: project_root/models/bert/bert_model_full
            device (str): 'cuda' hoặc 'cpu'
                         Default: auto-detect
        """
        if model_path is None:
            # Use relative path from project root
            project_root = Path(__file__).parent.parent
            model_path = project_root / "models" / "bert" / "bert_model_full"
        else:
            model_path = Path(model_path)
        
        # Auto-detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"🔧 Loading BERT model from: {model_path}")
        print(f"📍 Using device: {self.device.upper()}")
        
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            
            # Load model
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(model_path),
                num_labels=7,  # 7 mental health categories
            )
            self.model.to(self.device)
            self.model.eval()  # Set to evaluation mode
            
            print("✅ BERT model loaded successfully!")
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to load BERT model from {model_path}\n"
                f"Error: {e}\n"
                f"Make sure model directory contains 'config.json', 'pytorch_model.bin', "
                f"'tokenizer.json', etc."
            )
    
    def predict(self, text, return_all_scores=False):
        """
        Predict mental health label từ a single text.
        
        Args:
            text (str): Input text để classify
            return_all_scores (bool): Nếu True, return tất cả 7 confidence scores
        
        Returns:
            dict: {
                'predicted_label': int (0-6),
                'predicted_label_name': str,
                'confidence': float (0-1),
                'all_scores': list nếu return_all_scores=True
            }
        """
        if not text or not isinstance(text, str):
            raise ValueError("Text input must be non-empty string")
        
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding="max_length"
        ).to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
        
        # Calculate probabilities
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
        predicted_label = np.argmax(probabilities)
        confidence = float(probabilities[predicted_label])
        
        result = {
            'predicted_label': int(predicted_label),
            'predicted_label_name': MENTAL_HEALTH_LABELS[predicted_label],
            'confidence': confidence,
        }
        
        if return_all_scores:
            result['all_scores'] = {
                MENTAL_HEALTH_LABELS[i]: float(probabilities[i])
                for i in range(7)
            }
        
        return result
    
    def predict_from_aggregated_chat(self, chat_messages):
        """
        Predict nhãn từ aggregated chat messages (3 user responses).
        Phương pháp: Combine tất cả messages thành 1 text, rồi predict.
        
        Args:
            chat_messages (list): Danh sách các pesan user
                                 Ví dụ: ["msg1", "msg2", "msg3"]
        
        Returns:
            dict: Same format as predict()
        """
        if not chat_messages or not isinstance(chat_messages, list):
            raise ValueError("chat_messages must be non-empty list")
        
        # Combine messages
        combined_text = " ".join([str(msg).strip() for msg in chat_messages if msg])
        
        if not combined_text.strip():
            raise ValueError("No valid messages to process")
        
        return self.predict(combined_text, return_all_scores=True)
    
    def predict_batch(self, texts, batch_size=8):
        """
        Predict labels cho nhiều texts (batch processing).
        
        Args:
            texts (list): Danh sách các texts
            batch_size (int): Batch size cho processing
        
        Returns:
            list: Danh sách predictions
        """
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            
            for text in batch:
                try:
                    result = self.predict(text)
                    results.append(result)
                except Exception as e:
                    print(f"⚠️  Error predicting text: {e}")
                    results.append({
                        'predicted_label': -1,
                        'predicted_label_name': 'Unknown',
                        'confidence': 0.0,
                        'error': str(e)
                    })
        
        return results


# Utility function để test
def load_pretrained_model(model_name="distilbert-base-uncased"):
    """
    Download từ HuggingFace nếu model không có locally.
    Normally chỉ cần run 1 lần, model save locally.
    
    Args:
        model_name (str): HuggingFace model identifier
    
    Returns:
        tuple: (tokenizer, model)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=7
    )
    return tokenizer, model


# Example usage (for testing)
if __name__ == "__main__":
    print("⚠️  This module requires a pre-trained BERT model in data/bert_model/")
    print("   If model not found, training will fail.")
    print()
    print("📋 Expected directory structure:")
    print("   data/")
    print("   ├── bert_model/")
    print("   │   ├── config.json")
    print("   │   ├── pytorch_model.bin")
    print("   │   ├── tokenizer.json")
    print("   │   └── special_tokens_map.json")
    print()
    
    # Test prediction structure (won't actually run without model)
    print("Sample output structure from predict():")
    sample_output = {
        'predicted_label': 4,
        'predicted_label_name': 'Depression',
        'confidence': 0.95,
        'all_scores': {
            'Stress Management': 0.02,
            'Sleep Disorders': 0.01,
            'Anxiety Disorders': 0.05,
            'PTSD': 0.02,
            'Depression': 0.95,
            'OCD': 0.00,
            'Bipolar Disorder': 0.00
        }
    }
    print(sample_output)
