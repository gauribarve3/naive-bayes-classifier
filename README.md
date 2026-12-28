<div align="center">

# 🧮 Gaussian Naive Bayes: Bayes' Theorem, Coded by Hand

**Diagnosing tumours and predicting purchases with probability, plus a from-scratch version that matches scikit-learn.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gauribarve3/naive-bayes-classifier/blob/main/naive_bayes.ipynb)

</div>

---

## ✨ Highlights

- **Two real problems:** breast cancer diagnosis (569 tumours) and "will this user buy?" (400 users)
- **Naive Bayes written from scratch:** priors, Gaussian likelihoods, posteriors, no ML library
- **Fair head-to-head:** same features, same split, and the scratch version scores **exactly** what scikit-learn scores
- **Beyond accuracy:** precision, recall, F1, a confusion matrix and a Logistic Regression baseline

<p align="center">
  <img src="images/breast_cancer_correlation.png" width="48%" alt="Breast cancer correlation heatmap">
  <img src="images/social_ads_confusion_matrix.png" width="40%" alt="Confusion matrix">
</p>

## 🧪 What's inside

| # | Section | Dataset |
|:-:|---|---|
| 1 | EDA (correlations, histograms) + `GaussianNB` on 3 features | Breast cancer |
| 2 | Naive Bayes from scratch on all 5 features | Breast cancer |
| 3 | Fair comparison: scikit-learn vs scratch on identical data | Breast cancer |
| 4 | Encoding, scaling, distributions + `GaussianNB` | Social Network Ads |
| 5 | Classification report + Logistic Regression comparison | Social Network Ads |

## 📈 Results

| Model | Dataset | Accuracy |
|---|---|:-:|
| `GaussianNB`, 3 features | Breast cancer | 91.2% |
| **From-scratch Naive Bayes**, 5 features | Breast cancer | **94.7%** |
| `GaussianNB`, same 5 features and split | Breast cancer | **94.7%** |
| `GaussianNB` | Social Network Ads | **92.5%** |
| Logistic Regression (baseline) | Social Network Ads | 91.3% |

On Social Network Ads, Naive Bayes catches 82% of buyers (recall) and is right 90% of the time it predicts a purchase (precision).

> 💡 My from-scratch classifier and scikit-learn's `GaussianNB` give the **same 94.7%** on the same data: the maths in my code matches the library.

<p align="center"><img src="images/social_ads_distributions.png" width="90%" alt="Social Network Ads distributions"></p>

## 🧠 Key ideas

**Bayes' theorem:** P(class | x) ∝ P(class) × Π P(xᵢ | class)

- **Prior** P(class): how common each class is
- **Likelihood** P(xᵢ | class): a Gaussian bell curve per feature per class, from that class's mean and standard deviation
- **"Naive":** features are assumed independent given the class. That's rarely true, but it works surprisingly well
- **Prediction:** pick the class with the largest posterior

## 🚀 Run it

```bash
git clone https://github.com/gauribarve3/naive-bayes-classifier.git
cd naive-bayes-classifier
pip install -r requirements.txt
jupyter notebook naive_bayes.ipynb
```

## 📁 Data

- **Breast cancer:** the Wisconsin Diagnostic dataset, loaded from scikit-learn (same values as Kaggle's `Breast_cancer_data.csv`)
- **`Social_Network_Ads.csv`:** a widely used teaching dataset (gender, age, salary, purchased), included in this repo

## 🛠️ Tech stack

`Python` · `NumPy` · `pandas` · `scikit-learn` · `Seaborn` · `Matplotlib`

## 📚 What I learned

- Turning Bayes' theorem into working code, one probability at a time
- Why comparisons are only fair with the same features **and** the same split
- Accuracy alone hides things: precision and recall tell the real story per class

---

<sub>Part of my Machine Learning lab work.</sub>
