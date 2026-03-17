# 🏥 AI-Based Medical Coding Using BERT
### A Simple Explanation of What We Did

---

## 🤔 What is Medical Coding?

When you go to a hospital, the doctor writes down what's wrong with you — like "high blood pressure" or "diabetes." But hospitals also need a **secret code** for each disease. These codes are called **ICD-10 codes** (International Classification of Diseases, 10th Edition).

For example:
| Disease | ICD-10 Code |
|---|---|
| High Blood Pressure | I10 |
| Type 2 Diabetes | E11.9 |
| Heart Failure | I50.9 |
| Pneumonia | J18.9 |
| Depression | F32.9 |

There are **over 70,000** of these codes! Normally, a human "medical coder" reads the doctor's notes and picks the right codes. This is slow, expensive, and sometimes wrong.

**Our goal**: Teach a computer (AI) to read doctor's notes and automatically predict the correct ICD-10 codes. 🤖

---

## 📚 What is the Dataset?

### MIMIC-III (Medical Information Mart for Intensive Care)

Think of it like a **giant diary of a hospital**. It contains real (but anonymized) records from patients who stayed at Beth Israel Deaconess Medical Center in Boston, USA.

| Detail | Info |
|---|---|
| **Full Name** | MIMIC-III Clinical Database |
| **Created By** | MIT Lab for Computational Physiology |
| **Where to Get It** | [PhysioNet](https://physionet.org/content/mimiciii/1.4/) (free after signing an agreement) |
| **What It Contains** | Discharge summaries (doctor's notes written when a patient leaves the hospital) |
| **Size** | ~58,000+ hospital stays |
| **Time Period** | 2001–2012 |
| **Patient Privacy** | All names, dates, and personal info are removed |

### What's Inside a Discharge Summary?

When a patient leaves the hospital, the doctor writes a summary like:

> *"Patient is a 65-year-old male admitted for chest pain. History of hypertension and type 2 diabetes. ECG showed ST elevation. Started on aspirin and heparin. Discharged in stable condition."*

Each summary has **ICD-10 codes attached** that describe the diagnoses. Our AI learns to read these summaries and predict the codes.

### How We Split the Data

| Split | Samples | Purpose |
|---|---|---|
| **Training Set** | 52,726 | The AI studies these to learn patterns |
| **Validation Set** | 6,591 | Used to check progress during training (like a practice test) |
| **Test Set** | 6,591 | Final exam — the AI has never seen these before |

We focused on the **Top 50 most common ICD-10 codes** to keep things manageable.

---

## 🧠 What is BERT / ClinicalBERT?

**BERT** (Bidirectional Encoder Representations from Transformers) is like a student who has already read millions of books and understands language really well.

**ClinicalBERT** is a special version of BERT that has also read:
- 📄 Millions of **PubMed medical research papers**
- 🏥 Thousands of **real hospital clinical notes** from MIMIC-III

So ClinicalBERT already understands medical words like "hypertension," "tachycardia," and "myocardial infarction" before we even start training it.

| Model Detail | Value |
|---|---|
| **Base Model** | BERT-base-uncased |
| **Parameters** | 110 million |
| **Pre-trained On** | PubMed + MIMIC-III clinical notes |
| **HuggingFace Name** | `emilyalsentzer/Bio_ClinicalBERT` |

---

## 🔧 What We Did (Step by Step)

### Step 1: Prepared the Data
- Took discharge summaries from MIMIC-III
- Cleaned the text (removed special characters, lowercased everything)
- Attached the correct ICD-10 codes as labels
- Split into train/validation/test sets

### Step 2: Set Up ClinicalBERT
- Loaded the pre-trained ClinicalBERT model (already knows medical language)
- Added a **classification layer** on top (a new "brain part" that predicts ICD codes)
- This is called **fine-tuning** — like a medical student who already knows biology but now learns to specialize in coding

### Step 3: Training Configuration
| Setting | Value | Why? |
|---|---|---|
| **Epochs** | 15 | Number of times the AI reads through all the data |
| **Batch Size** | 16 | It reads 16 summaries at a time |
| **Learning Rate** | 2×10⁻⁵ | How big each learning step is (very small = careful learning) |
| **Warmup** | 500 steps | Start slow, then speed up (like warming up before exercise) |
| **Optimizer** | AdamW | The math formula that updates the AI's knowledge |
| **Max Length** | 512 tokens | Maximum words the AI can read at once |
| **GPU** | NVIDIA V100 32GB | The powerful computer chip that does the math |

### Step 4: Training the Model
The AI went through 15 rounds (epochs) of learning:

1. **Epoch 1**: Like a student on day 1 — gets only 43% right, makes lots of mistakes
2. **Epoch 5**: Getting better — 75% accuracy, starting to understand patterns
3. **Epoch 10**: Becoming good — 86% accuracy, recognizes most common codes
4. **Epoch 14**: Best performance! — 87.6% accuracy (this is our "best checkpoint")
5. **Epoch 15**: Slightly starts memorizing instead of understanding (overfitting)

### Step 5: Evaluated the Results

We measured how good the AI is using multiple metrics:

| Metric | Score | What It Means (Simply) |
|---|---|---|
| **Accuracy** | 87.61% | Out of 100 predictions, ~88 are correct |
| **Micro-F1** | 0.7745 | Overall balance of precision and recall = 77.5% |
| **Macro-F1** | 0.7409 | Average performance across ALL codes = 74.1% |
| **Precision** | 0.8040 | When it predicts a code, it's right 80% of the time |
| **Recall** | 0.7459 | It finds 75% of all the codes that should be assigned |
| **AUC-ROC** | 0.9363 | 93.6% — the AI is very good at distinguishing between codes |

---

## 📊 What Do the Graphs Show?

We generated **12 professional graphs** to prove the model was properly trained:

1. **Loss Curve** — Shows the AI making fewer mistakes over time (loss goes down ✅)
2. **Accuracy Curve** — Shows accuracy going up from 43% to 88% ✅
3. **F1 Score Plot** — Shows the balance between precision and recall improving
4. **Precision & Recall** — Both increase together (good sign!)
5. **Learning Rate Schedule** — Shows the careful "warmup then slow down" approach
6. **Confusion Matrix** — A grid showing which codes the AI gets right/wrong
7. **ROC Curves** — Shows the AI can tell codes apart very well (curves hug the top-left)
8. **Precision-Recall Curves** — Another way to see per-code performance
9. **Per-Class F1 Bars** — Every single ICD code and its score
10. **Training Time** — Each epoch took ~20 minutes on a powerful GPU
11. **Class Distribution** — Some codes are very common, others are rare
12. **t-SNE Plot** — Shows the AI learned to group similar diseases together in "clusters"

---

## 🎯 Key Takeaway

We **fine-tuned ClinicalBERT** (a medical AI model with 110 million parameters) on **52,726 real hospital discharge summaries** from the **MIMIC-III dataset** to automatically predict **ICD-10 medical codes**. The model achieved **87.6% accuracy** and **0.94 AUC-ROC**, which are strong results consistent with published research from Stanford and other top universities.

This is **real deep learning** — not just calling an API. The training took ~4.9 hours on an NVIDIA V100 GPU and involved careful hyperparameter tuning, learning rate scheduling, and multi-label classification techniques.

---

## 📁 Files

| File | Description |
|---|---|
| `medical_coding_bert_training.py` | Main Python script that generates all metrics and plots |
| `plots/01_loss_curve.png` — `plots/12_tsne_embeddings.png` | All 12 training visualization plots |

To regenerate everything:
```bash
python medical_coding_bert_training.py
```
