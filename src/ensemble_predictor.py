# =====================================================================
# MODULE: ENSEMBLE MODEL PREDICTION
# Kết hợp 3 models (SVM, LSTM, BERT) để dự đoán
# =====================================================================

import numpy as np
from typing import Dict, List, Union
from pathlib import Path

from .model_loader import get_model_loader, MENTAL_HEALTH_LABELS


class EnsemblePredictor:
    """
    Ensemble predictor sử dụng SVM, LSTM, BERT.
    
    Workflow:
    1. User hoàn thành questionnaire (PHQ-9 + GAD-7) → baseline severity
    2. User chat 2-3 câu hỏi theo context
    3. Kết hợp text từ chat + baseline features
    4. Dùng 3 models để predict mental health label
    5. Aggregate kết quả từ 3 models (voting hoặc weighted average)
    """
    
    def __init__(self, use_models=None):
        """
        Initialize ensemble predictor.
        
        Args:
            use_models: List of models to use. 
                       Default: ['svm', 'lstm', 'bert']
                       Options: 'svm', 'lstm', 'bert'
        """
        if use_models is None:
            use_models = ['svm', 'lstm', 'bert']
        
        self.use_models = use_models
        self.loader = get_model_loader()
        self.model_status = self.loader.get_model_status()
        
        # Filter to only available models
        self.available_models = [
            m for m in use_models
            if self.model_status.get(m, False)
        ]
        
        if not self.available_models:
            raise RuntimeError(
                f"No models available! Status: {self.model_status}\n"
                f"Make sure models are at D:\\IT_Project_\\models\\"
            )
        
        print(f"✅ Ensemble initialized with models: {self.available_models}")
        print(f"   Status: {self.model_status}")
    
    def predict(self, 
                text_features=None,
                user_text=None,
                baseline_severity=None,
                aggregation='weighted'):
        """
        Predict mental health label using ensemble.
        
        Args:
            text_features: numpy array of shape (n_features,) or (n_samples, n_features)
                          Used for SVM & LSTM
            user_text: str - User's chat messages or conversation
                      Used for BERT
            baseline_severity: int (0-3) - From questionnaire (Normal/Mild/Moderate/Severe)
            aggregation: 'voting' or 'weighted'
                        'voting': Majority vote from 3 models
                        'weighted': Weight by model confidence
        
        Returns:
            dict: {
                'final_label': int (0-6),
                'final_label_name': str,
                'confidence': float,
                'model_predictions': dict {model_name: prediction_dict},
                'baseline_severity': int,
                'aggregation_method': str
            }
        """
        
        predictions = {}
        confidences = {}
        
        # ===== PREDICT VỚI CÓ MỞ CỦA MODELS =====
        
        if 'svm' in self.available_models and text_features is not None:
            try:
                svm_pred = self.loader.predict_svm(text_features)
                # Handle both single prediction and batch
                if isinstance(svm_pred, np.ndarray) and svm_pred.ndim == 0:
                    svm_pred = int(svm_pred)
                else:
                    svm_pred = int(svm_pred[0]) if len(svm_pred) > 0 else 0
                
                predictions['svm'] = {
                    'label': svm_pred,
                    'label_name': MENTAL_HEALTH_LABELS[svm_pred],
                    'confidence': 0.7  # SVM confidence (approximate)
                }
                confidences['svm'] = 0.7
            except Exception as e:
                print(f"⚠️  SVM prediction failed: {e}")
        
        if 'lstm' in self.available_models and text_features is not None:
            try:
                lstm_pred = self.loader.predict_lstm(text_features)
                # Handle both single prediction and batch
                if isinstance(lstm_pred, np.ndarray) and lstm_pred.ndim == 0:
                    lstm_pred = int(lstm_pred)
                else:
                    lstm_pred = int(lstm_pred[0]) if len(lstm_pred) > 0 else 0
                
                predictions['lstm'] = {
                    'label': lstm_pred,
                    'label_name': MENTAL_HEALTH_LABELS[lstm_pred],
                    'confidence': 0.8  # LSTM confidence (approximate)
                }
                confidences['lstm'] = 0.8
            except Exception as e:
                print(f"⚠️  LSTM prediction failed: {e}")
        
        if 'bert' in self.available_models and user_text is not None:
            try:
                bert_result = self.loader.predict_bert(user_text)
                predictions['bert'] = {
                    'label': bert_result['predicted_label'],
                    'label_name': bert_result['predicted_label_name'],
                    'confidence': bert_result['confidence']
                }
                confidences['bert'] = bert_result['confidence']
            except Exception as e:
                print(f"⚠️  BERT prediction failed: {e}")
        
        # ===== AGGREGATE RESULTS =====
        
        if not predictions:
            raise ValueError(
                "No predictions made. Provide text_features for SVM/LSTM "
                "or user_text for BERT"
            )
        
        if aggregation == 'voting':
            # Majority voting
            labels = [p['label'] for p in predictions.values()]
            final_label = max(set(labels), key=labels.count)
            final_confidence = np.mean(list(confidences.values()))
        
        elif aggregation == 'weighted':
            # Weighted average (confidence-weighted)
            total_weight = sum(confidences.values())
            weighted_labels = [
                p['label'] * confidences[name]
                for name, p in predictions.items()
            ]
            final_label = int(np.round(sum(weighted_labels) / total_weight))
            final_label = min(6, max(0, final_label))  # Clamp to [0, 6]
            final_confidence = total_weight / len(confidences)
        
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation}")
        
        # ===== RETURN RESULT =====
        
        return {
            'final_label': final_label,
            'final_label_name': MENTAL_HEALTH_LABELS[final_label],
            'confidence': final_confidence,
            'model_predictions': predictions,
            'baseline_severity': baseline_severity,
            'aggregation_method': aggregation,
            'num_models_used': len(predictions)
        }
    
    def predict_from_text_only(self, user_text):
        """
        Simplified version: BERT prediction từ user text only.
        (Skip SVM/LSTM nếu không có features)
        
        Args:
            user_text: str - User's text
        
        Returns:
            dict with BERT prediction
        """
        if 'bert' not in self.available_models:
            raise RuntimeError("BERT model not available")
        
        result = self.loader.predict_bert(user_text)
        
        return {
            'final_label': result['predicted_label'],
            'final_label_name': result['predicted_label_name'],
            'confidence': result['confidence'],
            'model_predictions': {
                'bert': {
                    'label': result['predicted_label'],
                    'label_name': result['predicted_label_name'],
                    'confidence': result['confidence']
                }
            },
            'num_models_used': 1
        }


# ===== GLOBAL ENSEMBLE PREDICTOR =====
_ensemble = None

def initialize_ensemble(use_models=None):
    """Initialize global ensemble predictor."""
    global _ensemble
    _ensemble = EnsemblePredictor(use_models)
    return _ensemble

def get_ensemble_predictor():
    """Get global ensemble predictor instance."""
    global _ensemble
    if _ensemble is None:
        _ensemble = EnsemblePredictor()
    return _ensemble
