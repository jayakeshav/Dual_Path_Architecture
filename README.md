# Dual-Path Context Neural Network  
Lightweight Feature-Fusion Architecture for Tabular Classification

This repository implements a **Dual-Path Neural Network** designed for tabular classification tasks where both absolute counts and ratio-based features are important.  
The architecture separates these two feature types into two experts and fuses them using **unidirectional context transfer**.

---

## 📁 Project Structure

/
├── README.md
├── models/
│   └── dualpath.py          # Dual-Path model implementation
└── notebooks/
    ├── fraud.ipynb          # Credit Card Fraud Detection (Kaggle dataset)
    └── adult_income.ipynb   # UCI Adult Income Classification


**Note:**  
There is no `utils/` folder in this version of the project.

---

## 📐 Dual-Path Architecture (Unidirectional Context Transfer)

### **1. Ratio Expert**
- Input: Ratio / normalized features  
- Learns compact relationships (e.g., ratio_to_mean, ratio_to_std)  
- Produces a low-dimensional **context vector**  
- Does **not** receive context from the Absolute path  

### **2. Absolute Expert**
- Input: Raw numeric features (e.g., Time, Amount, engineered V-features)  
- Receives:
  - Raw features  
  - **context_R** from the Ratio Expert  
- Produces the **final prediction**

### Information Flow

Ratio Features ──▶ Ratio Expert ──▶ context_R ──▶ Absolute Expert ──▶ Prediction


This provides the Absolute path with a soft, global signal that stabilizes learning without losing magnitude information.

---

## 🎯 Why Dual Paths?

Traditional tabular preprocessing often fails when:

- Real-world numeric ranges vary wildly  
- Absolute values include extreme spikes  
- Ratios alone lose magnitude information  

**Dual-Path solves this via:**

✔ **Ratio Path** → stabilizes feature distribution  
✔ **Absolute Path** → preserves raw magnitude  
✔ **Context Vector** → fuses both signals cleanly  

---

## 📊 Included Notebooks

### **✓ fraud.ipynb — Credit Card Fraud Detection**
- Highly imbalanced dataset  
- Ratio context improves rare-class recall  

### **✓ adult_income.ipynb — UCI Adult Income**
- Real-world mixed features  
- Shows preprocessing + stable Dual-Path training  

---

## 🚀 How to Use

### 1. Import the model
```python
from models.dualpath import build_dualpath_model

    from models.dualpath import build_dualpath_model

```
2. Split your dataset accordingly
```python
    ratios   = df[ratio_columns].values
    absolute = df[absolute_columns].values
    labels   = df["label"].values
```

3. Build and train
```python
    model = build_dualpath_model(
        ratio_dim=ratios.shape[1],
        abs_dim=absolute.shape[1],
        context_dim=6
    )

    model.fit([ratios, absolute], labels, epochs=10, batch_size=512)
```

## 🧪 Results Summary

Across both datasets:
- The context-enhanced absolute expert outperforms single-stream baselines.
- Ratio features alone are weak, but excellent at providing stabilizing context.
- Absolute path predictions become more robust to distribution imbalance.

## 📝 Notes & Future Work

Current version uses unidirectional context transfer

### Future work:
- bidirectional context
- tokenized streaming architecture
- per-epoch context accumulation
- multi-expert dynamic routing

## 🔬  Dataset Credits

- Credit Card Fraud Detection
    Source: Kaggle / European card transactions dataset.

- UCI Adult Income Dataset
    Source: UCI ML Repository.

## 📎 License

This project is licensed under the MIT License.  
See the LICENSE file for details.

## 🙌 Author

Developed by Jaya K. C. Kotha
PhD Researcher — Hardware Security & AI
UC Irvine

Portions of design exploration and documentation were assisted by ChatGPT (OpenAI).
