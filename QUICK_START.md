# =====================================================================
# 🚀 HƯỚNG DẪN CHẠY STREAMLIT WEB APP
# Mental Health Assessment Chatbot
# =====================================================================

## 📋 YÊUITỒNG CỤ

### 1️⃣ CHUẨN BỊ FOLDER STRUCTURE

Đảm bảo model folder được cấu hình như sau:

```
D:\IT_Project_\models\
├── svm/
│   └── svm_model_full.pkl
├── lstm/
│   └── lstm_model_full.pt
└── bert/
    ├── config.json
    ├── model.safetensors (hoặc pytorch_model.bin)
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── special_tokens_map.json
    └── vocab.txt
```

📌 **LƯU Ý**: Models được đặt trong thư mục `models` ở root của `D:\IT_Project_\`

---

### 2️⃣ CÀI ĐẶT DEPENDENCIES

**Mở Terminal/PowerShell tại D:\IT_Project_\ và chạy:**

```bash
pip install -r requirements.txt
```

**Để cài GPU support (tùy chọn - nhanh hơn):**

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**Nếu lỗi setuptools:**
```bash
pip install --upgrade setuptools wheel
```

---

### 3️⃣ CHẠY STREAMLIT APP

**Từ thư mục D:\IT_Project_\ chạy:**

```bash
streamlit run app.py
```

**Output sẽ tương tự:**
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

2️⃣ **Streamlit sẽ tự mở browser**, hoặc nhận vào link `http://localhost:8501`

---

## 🧠 WORKFLOW ỨNG DỤNG

### **PHASE 1: QUESTIONNAIRE (Câu hỏi đánh giá)**
- Người dùng trả lời **16 câu hỏi**:
  - 9 câu PHQ-9 (Depression)
  - 7 câu GAD-7 (Anxiety)
- Mỗi câu từ 0-3 (Not at all → Nearly every day)
- **Output**: Baseline severity level (Normal/Mild/Moderate/Severe)

### **PHASE 2: CHATBOT CONVERSATION**
- Bot sẽ hỏi **2-3 follow-up questions** dựa trên baseline
- Mục đích: Làm rõ hơn tình trạng tâm lí
- Bot sử dụng `ChatbotEngine` để sinh câu hỏi thích hợp

### **PHASE 3: RESULTS & LABEL PREDICTION**
- **Kết hợp 3 models**:
  - **SVM**: Fast prediction từ text features
  - **LSTM**: Deep learning classification
  - **BERT**: Advanced NLP understanding
- **Output cuối cùng**: 7 mental health labels
  - Stress Management
  - Sleep Disorders
  - Anxiety Disorders
  - PTSD
  - Depression
  - OCD
  - Bipolar Disorder

- Hiển thị **confidence score** & recommendations

---

## ⚙️ MODULE STRUCTURE

```
D:\IT_Project_\
├── app.py                      # Main Streamlit app
├── requirements.txt            # Dependencies
├── config/
│   ├── __init__.py
│   ├── constants.py           # ✅ Updated with model paths
│   ├── questions.py
│   └── ...
├── src/
│   ├── __init__.py           # ✅ Updated with ModelLoader
│   ├── model_loader.py       # ✅ NEW - Load SVM, LSTM, BERT
│   ├── chatbot_engine.py
│   ├── sentiment_analyzer.py
│   ├── assessment_scoring.py
│   ├── model_inference.py
│   └── ...
├── data/
│   └── (CSV, TF-IDF vectorizer, etc.)
└── models/                     # ✅ Trained models folder
    ├── svm/
    ├── lstm/
    └── bert/
```

---

## 🔧 TROUBLESHOOTING

### ❌ Error: "SVM model not found at..."
**Nguyên nhân**: Model folder chưa được setup đúng

**Giải pháp**:
1. Đảm bảo models từ Kaggle được download
2. Kiểm tra path: `D:\IT_Project_\models\svm\svm_model_full.pkl`
3. Chạy lại: `streamlit run app.py`

---

### ❌ Error: "transformers or torch not installed"
**Giải pháp**:
```bash
pip install torch transformers
```

---

### ❌ Warning: "BERT model not available"
**Nguyên nhân**: Bert folder chưa có đầy đủ files

**Kiểm tra**:
```bash
dir D:\IT_Project_\models\bert
```

**Phải có các file**:
- config.json ✅
- model.safetensors (hoặc pytorch_model.bin) ✅
- tokenizer.json ✅
- vocab.txt ✅

---

### ❌ App quá chậm khi load models
**Giải pháp**: 
- Dùng GPU: `pip install torch --index-url https://download.pytorch.org/whl/cu118`
- Hoặc chạy lần đầu là load, lần sau sử dụng cache

---

## 📊 MODEL INFERENCE ENDPOINTS

### **SVM Prediction** (từ text features)
```python
from src import get_model_loader

loader = get_model_loader()
# Giả sử có X_test features
predictions = loader.predict_svm(X_test)  # Shape: (n_samples,)
```

### **LSTM Prediction** (từ text features)
```python
predictions = loader.predict_lstm(X_test)  # Shape: (n_samples,)
```

### **BERT Prediction** (từ raw text)
```python
result = loader.predict_bert("I'm feeling depressed and anxious lately")
# Output:
# {
#   'predicted_label': 4,
#   'predicted_label_name': 'Depression',
#   'confidence': 0.92,
#   'all_scores': {...}
# }
```

---

## 🌐 DEPLOYMENT (Tương lai)

Khi ready để deploy:

```bash
# Streamlit Cloud
streamlit run app.py --logger.level=error

# Docker
docker build -t mental-health-app .
docker run -p 8501:8501 mental-health-app
```

---

## ✅ CHECKLIST TRƯỚC CHẠY

- [ ] Models folder tại: `D:\IT_Project_\models\{svm,lstm,bert}` ✅
- [ ] requirements.txt install thành công
- [ ] `python -c "import streamlit; print(streamlit.__version__)"` → OK
- [ ] `python -c "import torch; print(torch.__version__)"` → OK
- [ ] `python -c "from transformers import AutoTokenizer"` → OK
- [ ] Folder structure match (src/, config/, models/)

---

## 🚀 RUN APP NGAY

```bash
cd D:\IT_Project_
streamlit run app.py
```

**✨ App sẽ mở tại: http://localhost:8501**

Enjoy! 🎉
