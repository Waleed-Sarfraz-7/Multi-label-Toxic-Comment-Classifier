# Toxic Comment Classifier

A deep learning-based multi-label text classification system designed to detect and categorize toxic comments on online platforms (such as Wikipedia talk pages). This project uses the dataset from the famous **Jigsaw Toxic Comment Classification Challenge** and implements a Recurrent Neural Network (RNN) using Long Short-Term Memory (LSTM) cells in Keras/TensorFlow.

---

## 📌 Project Overview
Online platforms frequently suffer from toxic behavior and harassment. Standard binary classification is often insufficient, as comments can be obscene, threatening, or identity-based hatred all at once. 

This project builds a **multi-label classifier** that outputs probabilities for six distinct categories of toxicity:
1. **Toxic**
2. **Severe Toxic**
3. **Obscene**
4. **Threat**
5. **Insult**
6. **Identity Hate**

---

## 📁 Project Structure

```directory
toxic-comment-classifier/
├── docs/
│   ├── Research_Paper.pdf               # Detailed academic/research context
│   └── Project_Poster.pdf               # Visual presentation of findings
├── data/
│   ├── Dataset_Link.txt                 # Reference links for downloading dataset
│   └── .gitkeep
├── results/
│   ├── dataset.png                      # Dataset class distribution plot
│   └── plots/
│       ├── f1_score, Accuracy.png       # Per-class classification metrics
│       ├── roc_curve.png                # Receiver Operating Characteristic curves
│       ├── training_validation_accuracy.png
│       ├── trainig_validation_loss.png  # Loss curves over epochs
│       ├── training_loss.png
│       └── validation_loss.png
├── jigsaw-toxic-comment-classification-challenge/
│   ├── train.csv                        # Main training set
│   ├── test.csv                         # Test set for submissions
│   ├── test_labels.csv                  # Ground truth test labels
│   └── sample_submission.csv
├── toxic_comment_classifier.ipynb       # Jupyter notebook with model training & evaluation
├── toxicity_model.h5                    # Saved Keras model file
└── tokenizer.pkl                        # Serialized Keras Tokenizer
```

---

## 📊 Dataset Analysis
The dataset contains comments labeled across the six toxicity categories. A notable challenge in this task is **extreme class imbalance**, as the vast majority of online comments are non-toxic, and certain categories (like threats) are extremely rare.

### Class Distribution Summary:
- **Toxic**: 15,294 samples
- **Obscene**: 8,449 samples
- **Insult**: 7,877 samples
- **Severe Toxic**: 1,595 samples
- **Identity Hate**: 1,405 samples
- **Threat**: 478 samples

![Class Distribution](results/dataset.png)

---

## 🛠️ Model Architecture & Training
The classifier is built using Keras/TensorFlow and consists of an Embedding layer followed by an LSTM network:

1. **Text Tokenization & Preprocessing**:
   - Limit vocabulary size to the top **20,000 words** (`MAX_NUM_WORDS`).
   - Standardize sequence length to **100 words** (`MAX_SEQ_LENGTH`), padding/truncating post-sequence.
   - Out-of-vocabulary (OOV) tokens are represented by `<OOV>`.
2. **Neural Network Layers**:
   - **Embedding Layer**: Transforms words into 128-dimensional dense vectors.
   - **LSTM Layer**: 64 recurrent units to capture sequential context.
   - **Dropout Layer (50%)**: Regularization to prevent overfitting.
   - **Dense Layer**: 64 units with ReLU activation.
   - **Output Layer**: 6 units with **Sigmoid activation** (essential for multi-label classification, outputting independent probabilities for each label).
3. **Training & Compilation**:
   - Loss function: `binary_crossentropy`
   - Optimizer: `adam`
   - **Early Stopping**: Monitored validation loss with a patience of 2 epochs. The model converged and training stopped after **4 epochs** to avoid overfitting.

| Training & Validation Loss | Training & Validation Accuracy |
|:---:|:---:|
| ![Loss Plot](results/plots/trainig_validation_loss.png) | ![Accuracy Plot](results/plots/training_validation_accuracy.png) |

---

## 📈 Evaluation & Performance
The model was evaluated using both classification report metrics (Precision, Recall, F1-Score) and ROC curves.

### 1. Classification Metrics Per Category
Due to the high class imbalance:
- **Frequent classes** (toxic, obscene, insult) achieve high F1-scores (~0.71 to 0.79).
- **Sparse classes** (threat, identity hate) achieve perfect or high Precision but low Recall because the model rarely flags them, minimizing false positives.

![Classification Metrics](results/plots/f1_score,%20Accuracy.png)

### 2. ROC Curves (Receiver Operating Characteristic)
The Area Under the Curve (AUC) is consistently high across all classes, indicating that the model holds strong discriminative power even under heavy class imbalance:
- **Obscene**: AUC = 0.99
- **Severe Toxic**: AUC = 0.99
- **Insult**: AUC = 0.98
- **Toxic**: AUC = 0.97
- **Threat**: AUC = 0.95
- **Identity Hate**: AUC = 0.95

![ROC Curve](results/plots/roc_curve.png)

---

## 🚀 How to Run & Inference

### Prerequisites
Install the required packages:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
```

### Inference Code Snippet
Use the following Python snippet to load the saved model and predict toxicity for new comments:

```python
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load the saved model and tokenizer
model = load_model("toxicity_model.h5")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Prediction configurations
MAX_SEQ_LENGTH = 100
label_cols = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']

def predict_toxicity(comment):
    # Preprocess comment
    seq = tokenizer.texts_to_sequences([comment])
    padded = pad_sequences(seq, maxlen=MAX_SEQ_LENGTH, padding='post')
    
    # Run prediction
    pred = model.predict(padded)[0]
    
    # Sort and display results
    results = {label: float(prob) for label, prob in zip(label_cols, pred)}
    results_sorted = dict(sorted(results.items(), key=lambda item: item[1], reverse=True))
    
    print(f"\nComment: \"{comment}\"")
    print("Toxicity Breakdown:")
    for label, prob in results_sorted.items():
        print(f" - {label}: {prob:.4%}")
        
    return results_sorted

# Test a comment
test_comment = "Yo chat I fr fw this shit"
predict_toxicity(test_comment)
```

---

## 📚 References & Research Context
A deeper exploration of methodology, baseline comparisons (e.g., Naive Bayes, Support Vector Machines), and theoretical analysis can be found in the accompanying files:
- **Research Paper**: [docs/Research_Paper.pdf](file:///docs/Research_Paper.pdf) covers systematic analysis, baseline validations, and extensive evaluation.
- **Project Poster**: [docs/Project_Poster.pdf](file:///docs/Project_Poster.pdf) presents a high-level summary of model pipelines, hyperparameters, and results.
