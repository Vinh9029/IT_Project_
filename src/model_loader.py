# =====================================================================
# MODULE: MODEL LOADER
# Load SVM, LSTM, BERT models từ D:\IT_Project_\models\
# =====================================================================

import pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except ImportError:
    raise ImportError("transformers not installed. Run: pip install transformers")

# ===== MENTAL HEALTH LABELS =====
MENTAL_HEALTH_LABELS = {
    0: "Stress Management",
    1: "Sleep Disorders",
    2: "Anxiety Disorders",
    3: "PTSD",
    4: "Depression",
    5: "OCD",
    6: "Bipolar Disorder"
}


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM Classifier - Match training architecture."""
    
    def __init__(self, input_size, hidden_size=256, num_layers=3, num_classes=7, dropout=0.4):
        super(BiLSTMClassifier, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out[:, -1, :]
        output = self.fc(lstm_out)
        return output


class ModelLoader:
    """Load and manage all 3 trained models."""
    
    def __init__(self, model_base_path=None):
        """
        Initialize model loader.
        
        Args:
            model_base_path: Path to models folder (D:\IT_Project_\models\)
                           If None, uses project_root/models
        """
        if model_base_path is None:
            # Assume models are in project root
            project_root = Path(__file__).parent.parent
            model_base_path = project_root / "models"
        else:
            model_base_path = Path(model_base_path)
        
        self.model_base_path = model_base_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize models as None
        self.svm_model = None
        self.lstm_model = None
        self.bert_model = None
        self.bert_tokenizer = None
        
        # Load all models
        self._load_svm()
        self._load_lstm()
        self._load_bert()
    
    def _load_svm(self):
        """Load SVM model."""
        try:
            svm_path = self.model_base_path / "svm" / "svm_model_full.pkl"
            if not svm_path.exists():
                raise FileNotFoundError(f"SVM model not found at {svm_path}")
            
            with open(svm_path, 'rb') as f:
                self.svm_model = pickle.load(f)
            
            print(f"✅ SVM model loaded from: {svm_path}")
        except Exception as e:
            print(f"❌ Failed to load SVM model: {e}")
            print(f"   Expected path: {self.model_base_path / 'svm' / 'svm_model_full.pkl'}")
            self.svm_model = None
    
    def _load_lstm(self):
        """Load LSTM model."""
        try:
            lstm_path = self.model_base_path / "lstm" / "lstm_model_full.pt"
            if not lstm_path.exists():
                raise FileNotFoundError(f"LSTM model not found at {lstm_path}")
            
            # Load state dict
            state_dict = torch.load(lstm_path, map_location=self.device)
            
            # Create model with default params (from training: 256 hidden, 3 layers)
            # We need input size - will infer from state dict
            # For now, we'll use a placeholder and actual input_size will be passed during prediction
            self.lstm_model = {
                'state_dict': state_dict,
                'hidden_size': 256,
                'num_layers': 3,
                'num_classes': 7,
                'dropout': 0.4
            }
            
            print(f"✅ LSTM model loaded from: {lstm_path}")
        except Exception as e:
            print(f"❌ Failed to load LSTM model: {e}")
            print(f"   Expected path: {self.model_base_path / 'lstm' / 'lstm_model_full.pt'}")
            self.lstm_model = None
    
    def _load_bert(self):
        """Load BERT model."""
        try:
            bert_path = self.model_base_path / "bert"
            if not bert_path.exists():
                raise FileNotFoundError(f"BERT model not found at {bert_path}")
            
            # Load tokenizer
            self.bert_tokenizer = AutoTokenizer.from_pretrained(str(bert_path))
            
            # Load model
            self.bert_model = AutoModelForSequenceClassification.from_pretrained(
                str(bert_path),
                num_labels=7
            )
            self.bert_model.to(self.device)
            self.bert_model.eval()
            
            print(f"✅ BERT model loaded from: {bert_path}")
        except Exception as e:
            print(f"❌ Failed to load BERT model: {e}")
            print(f"   Expected path: {self.model_base_path / 'bert'}")
            self.bert_model = None
    
    def predict_svm(self, features):
        """
        SVM prediction.
        
        Args:
            features: numpy array or sparse matrix of shape (n_samples, n_features)
        
        Returns:
            predictions: numpy array of shape (n_samples,)
        """
        if self.svm_model is None:
            raise RuntimeError("SVM model not loaded")
        
        return self.svm_model.predict(features)
    
    def predict_lstm(self, features):
        """
        LSTM prediction.
        
        Args:
            features: numpy array of shape (n_samples, n_features)
        
        Returns:
            predictions: numpy array of shape (n_samples,)
        """
        if self.lstm_model is None:
            raise RuntimeError("LSTM model not loaded")
        
        # Prepare input
        X_tensor = torch.FloatTensor(features).unsqueeze(1)  # Add sequence dimension
        
        # Create model instance
        lstm = BiLSTMClassifier(
            input_size=X_tensor.shape[2],
            hidden_size=self.lstm_model['hidden_size'],
            num_layers=self.lstm_model['num_layers'],
            num_classes=self.lstm_model['num_classes'],
            dropout=self.lstm_model['dropout']
        ).to(self.device)
        
        # Load weights
        lstm.load_state_dict(self.lstm_model['state_dict'])
        lstm.eval()
        
        # Predict
        with torch.no_grad():
            X_tensor = X_tensor.to(self.device)
            outputs = lstm(X_tensor)
            predictions = outputs.argmax(dim=1).cpu().numpy()
        
        return predictions
    
    def predict_bert(self, texts):
        """
        BERT prediction from text.
        
        Args:
            texts: list of strings or single string
        
        Returns:
            dict with predictions and confidence scores
        """
        if self.bert_model is None or self.bert_tokenizer is None:
            raise RuntimeError("BERT model not loaded")
        
        # Handle single string
        if isinstance(texts, str):
            texts = [texts]
        
        # Tokenize
        inputs = self.bert_tokenizer(
            texts,
            max_length=256,
            padding=True,
            truncation=True,
            return_tensors='pt'
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            logits = outputs.logits
            predictions = logits.argmax(dim=1).cpu().numpy()
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probs)):
            results.append({
                'text': texts[i],
                'predicted_label': int(pred),
                'predicted_label_name': MENTAL_HEALTH_LABELS.get(int(pred), "Unknown"),
                'confidence': float(prob[pred]),
                'all_scores': {MENTAL_HEALTH_LABELS[j]: float(prob[j]) for j in range(7)}
            })
        
        # Return single dict if single input
        if len(results) == 1:
            return results[0]
        return results
    
    def get_model_status(self):
        """Return status of all models."""
        return {
            'svm': self.svm_model is not None,
            'lstm': self.lstm_model is not None,
            'bert': self.bert_model is not None and self.bert_tokenizer is not None,
            'device': str(self.device)
        }


# ===== GLOBAL MODEL LOADER =====
_model_loader = None

def initialize_models(model_base_path=None):
    """Initialize global model loader."""
    global _model_loader
    _model_loader = ModelLoader(model_base_path)
    return _model_loader

def get_model_loader():
    """Get global model loader instance."""
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader()
    return _model_loader
