# =====================================================================
# MODULE: TRAIN MENTAL HEALTH CLASSIFICATION MODELS
# =====================================================================
# Support cả:
# 1. Command line: python train_models.py
# 2. Import module: from src.train_models import train_all_models
# =====================================================================

import pickle
from pathlib import Path
import warnings
import argparse
import sys

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Transformers
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

warnings.filterwarnings('ignore')

# =====================================================================
# SETUP
# =====================================================================

def setup_paths():
    """Setup data directory paths."""
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data"
    
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    return data_dir, project_root


def load_features(data_dir):
    """Load preprocessed features from Notebook 03."""
    print("="*80)
    print("LOADING FEATURES FROM NOTEBOOK 03")
    print("="*80)
    
    try:
        # Load scaled features
        with open(data_dir / "X_train_scaled.pkl", 'rb') as f:
            X_train = pickle.load(f)
        with open(data_dir / "X_val_scaled.pkl", 'rb') as f:
            X_val = pickle.load(f)
        with open(data_dir / "X_test_scaled.pkl", 'rb') as f:
            X_test = pickle.load(f)
        
        # Load labels
        with open(data_dir / "y_train.pkl", 'rb') as f:
            y_train = pickle.load(f)
        with open(data_dir / "y_val.pkl", 'rb') as f:
            y_val = pickle.load(f)
        with open(data_dir / "y_test.pkl", 'rb') as f:
            y_test = pickle.load(f)
        
        # Load label mapping
        with open(data_dir / "label_mapping.pkl", 'rb') as f:
            label_mapping = pickle.load(f)
        
        print(f"✓ X_train: {X_train.shape}")
        print(f"✓ X_val: {X_val.shape}")
        print(f"✓ X_test: {X_test.shape}")
        print(f"✓ y_train: {y_train.shape}")
        print(f"✓ y_val: {y_val.shape}")
        print(f"✓ y_test: {y_test.shape}")
        print(f"✓ Classes: {len(np.unique(y_train))}")
        print(f"✓ Label Mapping: {label_mapping}\n")
        
        return X_train, X_val, X_test, y_train, y_val, y_test, label_mapping
        
    except Exception as e:
        print(f"❌ Error loading features: {e}")
        raise


# =====================================================================
# MODEL 1: SVM
# =====================================================================

def train_svm(X_train, X_val, X_test, y_train, y_val, y_test, data_dir):
    """Train SVM model."""
    print("="*80)
    print("MODEL 1: LINEAR SVM")
    print("="*80)
    
    # Train
    print("\n▶ Training LinearSVC...")
    svm_model = LinearSVC(
        max_iter=2000,
        dual='auto',
        random_state=42,
        verbose=1
    )
    svm_model.fit(X_train, y_train)
    print("✓ SVM training complete")
    
    # Predict
    y_train_pred = svm_model.predict(X_train)
    y_val_pred = svm_model.predict(X_val)
    y_test_pred = svm_model.predict(X_test)
    
    # Evaluate
    print("\n" + "-"*80)
    print("SVM EVALUATION RESULTS")
    print("-"*80)
    
    results = {
        'Train Accuracy': accuracy_score(y_train, y_train_pred),
        'Val Accuracy': accuracy_score(y_val, y_val_pred),
        'Test Accuracy': accuracy_score(y_test, y_test_pred),
        'Train Macro-F1': f1_score(y_train, y_train_pred, average='macro'),
        'Val Macro-F1': f1_score(y_val, y_val_pred, average='macro'),
        'Test Macro-F1': f1_score(y_test, y_test_pred, average='macro'),
    }
    
    for metric, value in results.items():
        print(f"{metric:20s}: {value:.4f}")
    
    # Save
    svm_file = data_dir / "svm_model.pkl"
    with open(svm_file, 'wb') as f:
        pickle.dump(svm_model, f)
    print(f"\n✓ SVM model saved to {svm_file}")
    
    return svm_model, results, y_test_pred


# =====================================================================
# MODEL 2: BI-LSTM
# =====================================================================

class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM Classifier."""
    
    def __init__(self, input_size, hidden_size=128, num_layers=2, num_classes=7, dropout=0.3):
        super(BiLSTMClassifier, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out[:, -1, :]
        output = self.fc(lstm_out)
        return output


def train_lstm(X_train, X_val, X_test, y_train, y_val, y_test, num_classes, data_dir):
    """Train Bi-LSTM model."""
    print("\n" + "="*80)
    print("MODEL 2: BIDIRECTIONAL LSTM")
    print("="*80)
    
    # Prepare data
    print("\n▶ Preparing data for LSTM...")
    X_train_tensor = torch.FloatTensor(X_train.toarray() if hasattr(X_train, 'toarray') else X_train)
    X_val_tensor = torch.FloatTensor(X_val.toarray() if hasattr(X_val, 'toarray') else X_val)
    X_test_tensor = torch.FloatTensor(X_test.toarray() if hasattr(X_test, 'toarray') else X_test)
    
    y_train_tensor = torch.LongTensor(y_train)
    y_val_tensor = torch.LongTensor(y_val)
    y_test_tensor = torch.LongTensor(y_test)
    
    # Add sequence dimension
    X_train_tensor = X_train_tensor.unsqueeze(1)
    X_val_tensor = X_val_tensor.unsqueeze(1)
    X_test_tensor = X_test_tensor.unsqueeze(1)
    
    print(f"   ✓ X_train_tensor: {X_train_tensor.shape}")
    print(f"   ✓ X_val_tensor: {X_val_tensor.shape}")
    print(f"   ✓ X_test_tensor: {X_test_tensor.shape}")
    
    # DataLoaders
    batch_size = 32
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"   ✓ DataLoaders created (batch_size={batch_size})")
    
    # Model setup
    print("\n▶ Training Bi-LSTM Model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lstm_model = BiLSTMClassifier(
        input_size=X_train_tensor.shape[2],
        hidden_size=128,
        num_layers=2,
        num_classes=num_classes,
        dropout=0.3
    ).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(lstm_model.parameters(), lr=0.001)
    
    # Training loop
    num_epochs = 20
    best_val_acc = 0
    patience = 5
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Train
        lstm_model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = lstm_model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validate
        lstm_model.eval()
        val_correct = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = lstm_model(X_batch)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == y_batch).sum().item()
        
        val_acc = val_correct / len(y_val)
        
        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_lstm_state = lstm_model.state_dict().copy()
        else:
            patience_counter += 1
        
        if (epoch + 1) % 5 == 0:
            print(f"   Epoch {epoch+1}/{num_epochs} - Loss: {train_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        if patience_counter >= patience:
            print(f"   Early stopping at epoch {epoch+1}")
            break
    
    print("✓ Bi-LSTM training complete")
    lstm_model.load_state_dict(best_lstm_state)
    
    # Predict
    lstm_model.eval()
    with torch.no_grad():
        y_train_pred = lstm_model(X_train_tensor.to(device)).argmax(1).cpu().numpy()
        y_val_pred = lstm_model(X_val_tensor.to(device)).argmax(1).cpu().numpy()
        y_test_pred = lstm_model(X_test_tensor.to(device)).argmax(1).cpu().numpy()
    
    # Evaluate
    print("\n" + "-"*80)
    print("BI-LSTM EVALUATION RESULTS")
    print("-"*80)
    
    results = {
        'Train Accuracy': accuracy_score(y_train, y_train_pred),
        'Val Accuracy': accuracy_score(y_val, y_val_pred),
        'Test Accuracy': accuracy_score(y_test, y_test_pred),
        'Train Macro-F1': f1_score(y_train, y_train_pred, average='macro'),
        'Val Macro-F1': f1_score(y_val, y_val_pred, average='macro'),
        'Test Macro-F1': f1_score(y_test, y_test_pred, average='macro'),
    }
    
    for metric, value in results.items():
        print(f"{metric:20s}: {value:.4f}")
    
    # Save
    lstm_file = data_dir / "lstm_model.pt"
    torch.save(lstm_model.state_dict(), lstm_file)
    print(f"\n✓ LSTM model saved to {lstm_file}")
    
    return lstm_model, results, y_test_pred


# =====================================================================
# MODEL 3: BERT
# =====================================================================

class TextClassificationDataset:
    """Dataset for BERT text classification."""
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors='pt'
        )
        self.labels = torch.tensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return {
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'labels': self.labels[idx]
        }


def train_bert(X_train, X_val, X_test, y_train, y_val, y_test, 
               num_classes, label_mapping, data_dir):
    """Train BERT model."""
    print("\n" + "="*80)
    print("MODEL 3: BERT (TRANSFORMER)")
    print("="*80)
    
    # Load text data
    print("\n▶ Loading original text data for BERT...")
    try:
        train_df = pd.read_csv(data_dir / "train_processed.csv")
        val_df = pd.read_csv(data_dir / "val_processed.csv")
        test_df = pd.read_csv(data_dir / "test_processed.csv")
        
        text_column = 'statement_normalized' if 'statement_normalized' in train_df.columns else 'statement'
        
        train_texts = train_df[text_column].tolist()
        val_texts = val_df[text_column].tolist()
        test_texts = test_df[text_column].tolist()
        
        print(f"   ✓ Train texts: {len(train_texts)}")
        print(f"   ✓ Val texts: {len(val_texts)}")
        print(f"   ✓ Test texts: {len(test_texts)}")
    except Exception as e:
        print(f"❌ Error loading text data: {e}")
        raise
    
    # Load model
    print("\n▶ Loading BERT model and tokenizer...")
    model_name = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    bert_model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_classes
    )
    print(f"   ✓ Model: {model_name}")
    
    # Prepare datasets
    print("\n▶ Tokenizing texts...")
    train_dataset = TextClassificationDataset(train_texts, y_train, tokenizer, max_length=128)
    val_dataset = TextClassificationDataset(val_texts, y_val, tokenizer, max_length=128)
    
    print(f"   ✓ Train dataset: {len(train_dataset)} samples")
    print(f"   ✓ Val dataset: {len(val_dataset)} samples")
    
    # Training arguments
    print("\n▶ Setting up training arguments...")
    training_args = TrainingArguments(
        output_dir=str(data_dir / "bert_checkpoint"),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir=str(data_dir / "logs"),
        logging_steps=50,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        push_to_hub=False,
    )
    
    # Trainer
    print("\n▶ Creating Trainer and starting training...")
    trainer = Trainer(
        model=bert_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    
    train_result = trainer.train()
    print(f"   ✓ Training complete")
    print(f"   ✓ Final training loss: {train_result.training_loss:.4f}")
    
    # Predict
    print("\n▶ Generating predictions...")
    test_dataset = TextClassificationDataset(test_texts, y_test, tokenizer, max_length=128)
    
    pred_train = trainer.predict(train_dataset)
    pred_val = trainer.predict(val_dataset)
    pred_test = trainer.predict(test_dataset)
    
    y_train_pred = pred_train.predictions.argmax(-1)
    y_val_pred = pred_val.predictions.argmax(-1)
    y_test_pred = pred_test.predictions.argmax(-1)
    
    # Evaluate
    print("\n" + "-"*80)
    print("BERT EVALUATION RESULTS")
    print("-"*80)
    
    results = {
        'Train Accuracy': accuracy_score(y_train, y_train_pred),
        'Val Accuracy': accuracy_score(y_val, y_val_pred),
        'Test Accuracy': accuracy_score(y_test, y_test_pred),
        'Train Macro-F1': f1_score(y_train, y_train_pred, average='macro'),
        'Val Macro-F1': f1_score(y_val, y_val_pred, average='macro'),
        'Test Macro-F1': f1_score(y_test, y_test_pred, average='macro'),
    }
    
    for metric, value in results.items():
        print(f"{metric:20s}: {value:.4f}")
    
    # Save
    bert_file = data_dir / "bert_model"
    bert_model.save_pretrained(bert_file)
    tokenizer.save_pretrained(bert_file)
    print(f"\n✓ BERT model saved to {bert_file}")
    
    return bert_model, results, y_test_pred


# =====================================================================
# MODEL COMPARISON & VISUALIZATIONS
# =====================================================================

def compare_and_visualize(svm_results, lstm_results, bert_results, 
                         y_test, y_test_pred_svm, y_test_pred_lstm, y_test_pred_bert, 
                         data_dir):
    """Compare models and create visualizations."""
    print("\n" + "="*80)
    print("MODEL COMPARISON & VISUALIZATIONS")
    print("="*80)
    
    # Create comparison dataframe
    comparison_data = {
        'Model': ['SVM', 'Bi-LSTM', 'BERT'],
        'Train Accuracy': [svm_results['Train Accuracy'], lstm_results['Train Accuracy'], bert_results['Train Accuracy']],
        'Val Accuracy': [svm_results['Val Accuracy'], lstm_results['Val Accuracy'], bert_results['Val Accuracy']],
        'Test Accuracy': [svm_results['Test Accuracy'], lstm_results['Test Accuracy'], bert_results['Test Accuracy']],
        'Train Macro-F1': [svm_results['Train Macro-F1'], lstm_results['Train Macro-F1'], bert_results['Train Macro-F1']],
        'Val Macro-F1': [svm_results['Val Macro-F1'], lstm_results['Val Macro-F1'], bert_results['Val Macro-F1']],
        'Test Macro-F1': [svm_results['Test Macro-F1'], lstm_results['Test Macro-F1'], bert_results['Test Macro-F1']],
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    print("\n" + comparison_df.to_string(index=False))
    
    best_idx = comparison_df['Test Accuracy'].idxmax()
    best_model = comparison_df.loc[best_idx, 'Model']
    best_acc = comparison_df.loc[best_idx, 'Test Accuracy']
    
    print(f"\n🏆 BEST MODEL: {best_model} (Test Accuracy: {best_acc:.4f})")
    
    # Save comparison
    comparison_df.to_csv(data_dir / "model_comparison.csv", index=False)
    print(f"✓ Comparison saved to model_comparison.csv")
    
    # Visualizations
    print("\n▶ Creating visualizations...")
    
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    # Model comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    comparison_df[['Model', 'Train Accuracy', 'Val Accuracy', 'Test Accuracy']].set_index('Model').plot(
        kind='bar', ax=axes[0], width=0.8
    )
    axes[0].set_title('Model Comparison: Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_ylim([0.5, 1.0])
    axes[0].legend(loc='lower right')
    
    comparison_df[['Model', 'Train Macro-F1', 'Val Macro-F1', 'Test Macro-F1']].set_index('Model').plot(
        kind='bar', ax=axes[1], width=0.8
    )
    axes[1].set_title('Model Comparison: Macro-F1', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Macro-F1 Score')
    axes[1].set_ylim([0.5, 1.0])
    axes[1].legend(loc='lower right')
    
    plt.tight_layout()
    plt.savefig(data_dir / "model_comparison.png", dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved model_comparison.png")
    plt.close()
    
    # Confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    
    cm_svm = confusion_matrix(y_test, y_test_pred_svm)
    sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False)
    axes[0].set_title('SVM Confusion Matrix', fontweight='bold')
    
    cm_lstm = confusion_matrix(y_test, y_test_pred_lstm)
    sns.heatmap(cm_lstm, annot=True, fmt='d', cmap='Greens', ax=axes[1], cbar=False)
    axes[1].set_title('Bi-LSTM Confusion Matrix', fontweight='bold')
    
    cm_bert = confusion_matrix(y_test, y_test_pred_bert)
    sns.heatmap(cm_bert, annot=True, fmt='d', cmap='Oranges', ax=axes[2], cbar=False)
    axes[2].set_title('BERT Confusion Matrix', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(data_dir / "confusion_matrices.png", dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved confusion_matrices.png")
    plt.close()
    
    print("\n✓ All visualizations complete!")
    
    return comparison_df


# =====================================================================
# MAIN TRAINING FUNCTION
# =====================================================================

def train_all_models(verbose=True):
    """Train all 3 models."""
    data_dir, project_root = setup_paths()
    
    # Load features
    X_train, X_val, X_test, y_train, y_val, y_test, label_mapping = load_features(data_dir)
    num_classes = len(np.unique(y_train))
    
    # Train models
    svm_model, svm_results, y_test_pred_svm = train_svm(
        X_train, X_val, X_test, y_train, y_val, y_test, data_dir
    )
    
    lstm_model, lstm_results, y_test_pred_lstm = train_lstm(
        X_train, X_val, X_test, y_train, y_val, y_test, num_classes, data_dir
    )
    
    bert_model, bert_results, y_test_pred_bert = train_bert(
        X_train, X_val, X_test, y_train, y_val, y_test, 
        num_classes, label_mapping, data_dir
    )
    
    # Compare and visualize
    comparison_df = compare_and_visualize(
        svm_results, lstm_results, bert_results,
        y_test, y_test_pred_svm, y_test_pred_lstm, y_test_pred_bert,
        data_dir
    )
    
    # Summary
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"""
✓ SVM model saved to: {data_dir / 'svm_model.pkl'}
✓ LSTM model saved to: {data_dir / 'lstm_model.pt'}
✓ BERT model saved to: {data_dir / 'bert_model'}
✓ Comparison saved to: {data_dir / 'model_comparison.csv'}
✓ Visualizations saved to: {data_dir / 'model_comparison.png'}, confusion_matrices.png
    """)
    
    return {
        'svm': svm_model,
        'lstm': lstm_model,
        'bert': bert_model,
        'comparison': comparison_df
    }


# =====================================================================
# CLI INTERFACE
# =====================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Mental Health Classification Models (SVM, Bi-LSTM, BERT)"
    )
    parser.add_argument(
        '--model',
        choices=['all', 'svm', 'lstm', 'bert'],
        default='all',
        help='Which model(s) to train (default: all)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        default=True,
        help='Verbose output (default: True)'
    )
    
    args = parser.parse_args()
    
    print(f"""
╔════════════════════════════════════════════════════════════════╗
║     Mental Health Text Classification - Model Training         ║
║                                                                ║
║  Models: SVM, Bi-LSTM, BERT                                    ║
║  Dataset: 15,000 mental health statements (7 classes)          ║
║                                                                ║
║  Usage:                                                        ║
║    python train_models.py                  # Train all models  ║
║    python train_models.py --model svm      # Train SVM only    ║
║    python train_models.py --model bert     # Train BERT only   ║
╚════════════════════════════════════════════════════════════════╝
    """)
    
    try:
        train_all_models(verbose=args.verbose)
        print("\n✓ All training completed successfully!")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        sys.exit(1)
