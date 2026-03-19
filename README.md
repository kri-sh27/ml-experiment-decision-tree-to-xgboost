# 🚀 ML Model Comparison: Decision Tree vs Random Forest vs XGBoost

This project demonstrates a practical comparison of three popular machine learning models:

* 🌳 Decision Tree
* 🌲 Random Forest
* ⚡ XGBoost

The models are evaluated on the **Breast Cancer dataset** to understand performance, overfitting, and generalization.

---

## 📊 Dataset

* Source: `sklearn.datasets.load_breast_cancer`
* Samples: **569**
* Features: **30 numerical features**
* Target:

  * `0 → Malignant`
  * `1 → Benign`

---

## 🧠 Objective

* Compare model performance
* Analyze overfitting vs generalization
* Understand ensemble learning benefits
* Evaluate feature importance
* Apply early stopping in boosting

---

## 🔀 Data Splitting

The dataset is split into:

* **Train Set (~70%)** → Model training
* **Validation Set (~15%)** → Hyperparameter tuning
* **Test Set (~15%)** → Final evaluation

---

## ⚙️ Models Used

### 1️⃣ Decision Tree

* Baseline model
* No depth restriction (initially)
* Observed **overfitting**

### 2️⃣ Random Forest

* Ensemble of multiple trees
* Reduces variance
* Improves generalization

### 3️⃣ XGBoost

* Gradient boosting algorithm
* Learns from previous errors
* High performance on structured data

---

## 📈 Experiments Performed

### ✅ Overfitting Analysis

* Compared train vs validation accuracy
* Observed large gap in Decision Tree

### ✅ Depth Tuning

* Tested `max_depth` from 1 to 20
* Found optimal depth balancing bias-variance

### ✅ Random Forest Scaling

* Tested number of trees: `1 → 200`
* Accuracy improves and stabilizes

### ✅ XGBoost Training

* Tuned parameters:

  * `n_estimators`
  * `learning_rate`
  * `max_depth`

### ✅ Early Stopping

* Prevents overfitting
* Stops training when validation stops improving

---

## 📊 Results Summary

| Model         | Performance                            |
| ------------- | -------------------------------------- |
| Decision Tree | Overfitting, lower validation accuracy |
| Random Forest | Better generalization                  |
| XGBoost       | Best performance                       |

---

## 🔍 Feature Importance

### Random Forest

* Mean Radius
* Mean Texture
* Mean Perimeter

### XGBoost

* Mean Radius
* Mean Perimeter
* Worst Area

👉 Helps understand which features impact predictions most.

---

## 🏆 Key Learnings

* ❌ Decision Trees overfit easily without constraints
* ✅ Random Forest reduces variance using bagging
* ⚡ XGBoost provides best accuracy using boosting
* 🎯 Hyperparameter tuning is critical
* ⏱ Early stopping improves efficiency

---

## 📁 Project Structure

```
ml-experiment-decision-tree-to-xgboost/
│
├── data/
├── notebooks/
├── src/
├── results/
├── images/
├── README.md
├── requirements.txt
```

---

## 🛠️ Tech Stack

* Python 🐍
* NumPy
* Pandas
* Scikit-learn
* XGBoost
* Matplotlib

---

## ▶️ How to Run

```bash
# Clone repo
git clone https://github.com/kri-sh27/ml-experiment-decision-tree-to-xgboost.git

# Navigate
cd ml-experiment-decision-tree-to-xgboost

# Install dependencies
pip install -r requirements.txt

# Run script
python ml-experiment-decision-tree-to-xgboost.py
```

---

## 📌 Future Improvements

* Hyperparameter tuning with GridSearchCV
* Cross-validation
* Model deployment (Flask / FastAPI)
* MLOps pipeline (CI/CD integration)

---

## 👨‍💻 Author

**Krishnat Hogale**
DevOps & Automation Enthusiast | Exploring ML & MLOps

---

## ⭐ If You Like This Project

Give it a ⭐ on GitHub and share your feedback!

