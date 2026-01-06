# 🚨 Fraud Detection & Transaction Risk Analytics

This repository implements **machine learning models for credit card fraud detection**, focusing on **imbalanced data handling, transaction risk analysis, and model evaluation**.

The project demonstrates how **classification models** can be applied to detect fraudulent financial transactions using real-world transaction data.

This work forms part of **Aureus Capital Intelligence (demo-stage)** and is intended for **data science and risk analytics demonstration purposes**.

---

## 🎯 Objectives

- Identify fraudulent transactions
- Handle severe class imbalance
- Compare linear and tree-based models
- Evaluate fraud models using risk-appropriate metrics

---

## 🔬 Modeling Approach

### Data Analysis
- Fraud vs non-fraud class distribution
- Transaction amount behavior by class
- Exploratory visualization

### Models Implemented
- Logistic Regression (class-weighted)
- Random Forest Classifier (class-weighted)

---

## 📊 Key Techniques Used

- Train-test split with stratification
- Feature scaling (transaction amount)
- Cost-sensitive learning via class weights
- ROC-AUC evaluation
- Confusion matrix analysis
- Feature importance analysis (Random Forest)

---

## 📈 Model Evaluation

- Classification reports
- ROC-AUC score
- Confusion matrix visualization
- Top predictive feature identification

---

## 🛠️ Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn

---

## 🧪 Example Outputs

- Fraud detection classification report
- ROC-AUC performance metrics
- Feature importance ranking
- Confusion matrix heatmap

---

## 🚀 Future Enhancements

- SMOTE & resampling methods
- Anomaly detection models
- SHAP explainability
- Real-time transaction scoring API
- Streamlit fraud dashboard

---

## ⚠️ Disclaimer

This project is a **demonstration model** and is **not deployed in a production fraud environment**.

---

## 👤 Author

**Tebogo Mnisi**  
Data Scientist | Credit Risk & Fraud Analytics  
Founder – Aureus Capital Intelligence (Demo)
