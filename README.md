# 🚀 Magic Gamma Classification using Machine Learning

## 📌 Project Overview
This project focuses on classifying gamma rays and hadrons using machine learning algorithms.  
The dataset is processed, visualized, and trained using multiple models to compare performance.

---

## 📂 Dataset
- Dataset: MAGIC Gamma Telescope Dataset
- Features:
  - fLength, fWidth, fSize, fConc, fConc1
  - fAsym, fM3Long, fM3Trans, fAlpha, fDist
- Target:
  - Class (g = gamma → 1, h = hadron → 0)

---

## ⚙️ Technologies Used

- Python 🐍
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn

---

## 🔄 Project Workflow

### 1. Data Loading
- Loaded dataset using Pandas
- Assigned column names
- Converted categorical labels into numerical values

### 2. Data Visualization
- Plotted histograms for each feature
- Compared distributions between gamma and hadron classes

### 3. Data Preprocessing
- Shuffled dataset
- Split into:
  - Training (60%)
  - Validation (20%)
  - Testing (20%)

### 4. Feature Scaling
- Applied StandardScaler to normalize data

### 5. Handling Imbalance
- Used RandomOverSampler to balance classes in training data

---

## 🤖 Models Used

### 1. K-Nearest Neighbors (KNN)
- n_neighbors = 1

### 2. Naive Bayes
- GaussianNB

### 3. Logistic Regression

### 4. Support Vector Machine (SVM)

---

## 📊 Evaluation

- Used classification_report from sklearn
- Metrics:
  - Precision
  - Recall
  - F1-score
  - Accuracy

---

## 📈 Results
All models were trained and evaluated on the test dataset.  
Performance comparison helps in selecting the best model.

---

## 🧠 Key Learnings

- Data preprocessing is crucial for ML performance
- Feature scaling improves model accuracy
- Handling imbalanced datasets is important
- Different models perform differently on same data

---