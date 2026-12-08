# 💳 Credit Card Fraud Detection Using Machine Learning

## 📌 Project Overview

This project focuses on detecting fraudulent credit card transactions using Machine Learning.

The main objective is to identify suspicious transactions while minimizing false alarms. The project addresses the challenge of highly imbalanced datasets, where fraudulent transactions represent a very small percentage of all transactions.

A **Random Forest Classifier with SMOTE** was selected and optimized to improve fraud detection performance.

The project also includes an interactive **Streamlit web application** that allows users to upload transaction data and identify potentially fraudulent transactions.

## 🎯 Objectives

- Detect fraudulent credit card transactions.
- Analyze and understand highly imbalanced financial data.
- Compare multiple Machine Learning classification algorithms.
- Apply SMOTE to handle class imbalance.
- Optimize model hyperparameters using RandomizedSearchCV.
- Optimize the prediction threshold using validation data.
- Build an interactive Streamlit application for fraud prediction.

## 📊 Dataset

**Dataset:** Credit Card Fraud Detection

**Source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Dataset information:

- Total Transactions: 284,807
- Total Features: 30
- Target Variable: `Class`
- Legitimate Transactions: 284,315
- Fraudulent Transactions: 492

The dataset contains:
- `Time`: Time elapsed between each transaction and the first transaction.
- `V1` to `V28`: Anonymized features obtained through PCA transformation.
- `Amount`: Transaction amount.
- `Class`: Target variable (0 = Legitimate, 1 = Fraudulent).

**Note:** The original dataset is not included in this repository due to its large file size. Download it from Kaggle to reproduce the analysis.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Joblib
- Jupyter Notebook
- Streamlit

## ⚙️ Machine Learning Workflow

1. Data Collection and Loading
2. Data Exploration and Understanding
3. Exploratory Data Analysis (EDA)
4. Data Preprocessing
5. Feature Scaling using StandardScaler
6. Train-Test Split
7. Model Training and Comparison
8. Handling Class Imbalance using SMOTE
9. Hyperparameter Tuning using RandomizedSearchCV
10. Prediction Threshold Optimization
11. Model Evaluation
12. Model Saving using Joblib
13. Streamlit Web Application Development

## 🤖 Models Compared

The following Machine Learning algorithms were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Linear Support Vector Machine (SVM)
- Gaussian Naive Bayes
- Gradient Boosting
- AdaBoost
- Bagging Classifier

After comparing the models, Random Forest with SMOTE was selected for further optimization.

## 🏆 Final Model

**Algorithm:** Random Forest Classifier  
**Sampling Technique:** SMOTE  
**Hyperparameter Optimization:** RandomizedSearchCV  
**Optimized Prediction Threshold:** 0.7

### Best Hyperparameters

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| max_depth | None |
| min_samples_split | 5 |
| min_samples_leaf | 4 |
| max_features | sqrt |

## 📈 Model Performance

Final evaluation results on the test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.95% |
| Precision | 95.65% |
| Recall | 73.33% |
| F1-Score | 83.02% |
| ROC-AUC | 97.38% |
| PR-AUC | 82.88% |

### Confusion Matrix

| | Predicted Normal | Predicted Fraud |
|---|---:|---:|
| Actual Normal | 56,653 | 3 |
| Actual Fraud | 24 | 66 |

**Observations:**
- 66 fraudulent transactions were correctly detected.
- 24 fraudulent transactions were missed.
- 3 legitimate transactions were incorrectly classified as fraudulent.

The prediction threshold of 0.7 was selected based on the highest F1-score among the tested thresholds on validation data.

**Note:** Accuracy alone is not sufficient for evaluating fraud detection because the dataset is highly imbalanced. Precision, recall, F1-score, and PR-AUC are also important.

## 🌐 Streamlit Web Application

The project includes an interactive web application built using Streamlit.

### Application Features

- Upload transaction data in CSV format.
- Predict fraudulent and legitimate transactions.
- Display fraud probability for each transaction.
- View the number of detected fraudulent transactions.
- Display fraudulent transactions separately.
- Download detected fraudulent transactions.
- Download complete prediction results.

The application uses the saved model and scaler to process uploaded data and generate predictions.

## 📁 Project Structure

```text
Credit_Card_Fraud_Detection/
│
├── app.py
├── fraud_detection_complete.pkl
├── requirements.txt
│
├── dataset/
│   └── creditcard.csv (download separately)
│
└── notebook/
    └── Fraud_Detection.ipynb
```

## 🚀 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd credit-card-fraud-detection
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 📂 Input Data Format

The application accepts CSV files containing the transaction features:

- Time
- V1 to V28
- Amount

The `Class` column is optional and can be included when actual labels are available for comparison.

## 🔮 Future Improvements

- Deploy the application on Streamlit Community Cloud.
- Experiment with additional Machine Learning algorithms.
- Improve fraud detection recall.
- Explore Deep Learning approaches.
- Integrate real-time transaction monitoring.
- Improve the user interface and visual analytics.

## 👨‍💻 Author

**Rudra Patel**

GitHub: [rudrajpatel1802](https://github.com/rudrajpatel1802)

---

⭐ If you find this project useful, consider giving the repository a star!

**Disclaimer:** This project is developed for educational and demonstration purposes. It is not intended to be used as a production banking fraud detection system.
