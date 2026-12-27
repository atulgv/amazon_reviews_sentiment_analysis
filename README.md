# ⭐ Rating Prediction System Using Machine Learning & NLP

A machine learning-based rating prediction system that uses Natural Language Processing (NLP) to predict ratings from **1 to 5** based on textual tags and descriptions.

The project implements TF-IDF vectorization, multiple machine learning algorithms, class imbalance handling, hyperparameter tuning, and a Streamlit web application for interactive predictions.

## Project Overview

The objective of this project is to predict numerical ratings based on textual information.

The dataset was download from [HuggingFace](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/blob/main/raw/review_categories/All_Beauty.jsonl).

The dataset contains **672,057 samples**, with `tags` as the input feature and `rating` as the target variable after cleaning.

The project explores different classification algorithms to identify the most suitable model while addressing challenges such as class imbalance and overlapping text features.

### Key Features

- Text preprocessing and feature extraction using TF-IDF
- Unigram and bigram text representation
- Multiclass rating prediction (1–5)
- Class imbalance handling using balanced class weights
- Comparison of multiple machine learning models
- Hyperparameter tuning using RandomizedSearchCV
- Evaluation using classification and regression metrics
- Interactive Streamlit web application
- Model serialization using Joblib

---

## 📊 Dataset Information

| Property | Description |
|----------|-------------|
| Total Samples | 672,057 |
| Training Samples | 537,645 |
| Testing Samples | 134,412 |
| Input Feature | `tags` |
| Target Variable | `rating` |
| Prediction Type | Multiclass Classification |
| Number of Classes | 5 |
| Rating Range | 1–5 |
| Train-Test Split | 80:20 |

### Input Feature

**tags**

Contains textual tags, keywords, or descriptions associated with an item.

### Target Variable

**rating**

Represents the numerical rating assigned to an item.

Possible values:

- 1
- 2
- 3
- 4
- 5

### Class Imbalance

The dataset exhibits significant class imbalance.

Rating 5 accounts for approximately 59% of the test samples.

This imbalance creates challenges when predicting minority classes, particularly ratings 2, 3, and 4.

---

## 🛠️ Technologies Used

### Programming Language
- Python

### Libraries
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Joblib
- Streamlit

### Machine Learning Techniques
- TF-IDF Vectorization
- Multiclass Classification
- Class Weight Balancing
- Hyperparameter Optimization
- Cross-Validation
- Model Evaluation

---

## Machine Learning Workflow

### 1. Data Preparation

- Selected the `tags` column as the input feature.
- Selected the `rating` column as the target.
- Divided the dataset into training and testing sets.
- Handled missing text values before vectorization.

### 2. Train-Test Split


### 3. Text Vectorization

TF-IDF (Term Frequency-Inverse Document Frequency) converts textual information into numerical features suitable for machine learning algorithms.

### TF-IDF Configuration

| Parameter | Value | Purpose |
|-----------|-------|---------|
| max_features | 20,000 | Limits vocabulary size |
| ngram_range | (1, 2) | Includes unigrams and bigrams |
| min_df | 5 | Removes very rare terms |
| max_df | 0.95 | Filters extremely common terms |
| sublinear_tf | True | Applies logarithmic term frequency scaling |
| strip_accents | unicode | Normalizes accented characters |
| dtype | float32 | Reduces memory usage |

---

## 🤖 Machine Learning Models

The following models were evaluated:

1. Logistic Regression Model
2. Balanced Logistic Regression
3. Balanced Linear Support Vector Classifier
4. Balanced SGDClassifier
5. Hyperparameter-Tuned SGDClassifier

Balanced class weights were introduced to reduce the impact of class imbalance.

---

## 📈 Model Performance Comparison

| Model | Accuracy | Macro F1 | MAE | RMSE |
|-------|----------|----------|-----|------|
| Logistic Regression | **68.31%** | 0.4000 | **0.7275** | 1.4644 |
| Balanced Logistic Regression | 48.37% | 0.3960 | 0.9604 | 1.5080 |
| Balanced LinearSVC | 56.89% | 0.4035 | 1.0665 | 1.8376 |
| Balanced SGDClassifier | 65.46% | **0.4278** | 0.7429 | **1.4549** |
| Tuned SGDClassifier | 64.99% | ~0.426 | 0.7484 | 1.4557 |

### Best Performing Models

**Best Accuracy:** Original Model (68.31%)

**Best Macro F1:** Balanced SGDClassifier (0.4278)

**Lowest MAE:** Original Model (0.7275)

**Lowest RMSE:** Balanced SGDClassifier (1.4549)

### Selected Model

**Balanced SGDClassifier**

This model was selected because it achieved the highest macro F1 score among the evaluated models.

Macro F1 is particularly important for this project because the dataset contains imbalanced rating classes.

---

##  Hyperparameter Tuning

Hyperparameter optimization was performed using RandomizedSearchCV.

### Search Configuration

- Cross-validation folds: 3
- Random parameter combinations: 10
- Total model fits: 30
- Optimization metric: Macro F1

### Best Cross-Validation Score

```text
Macro F1: 0.4241
```

The tuned model achieved slightly lower test performance than the original Balanced SGDClassifier configuration.

Therefore, the untuned Balanced SGDClassifier was retained as the preferred model.

---

## 📊 Classification Report

The tuned SGDClassifier produced the following results:

| Rating | Precision | Recall | F1 Score | Support |
|--------|-----------|--------|----------|---------|
| 1 | 0.64 | 0.46 | 0.53 | 20,042 |
| 2 | 0.34 | 0.17 | 0.22 | 8,513 |
| 3 | 0.46 | 0.21 | 0.28 | 10,962 |
| 4 | 0.37 | 0.27 | 0.31 | 15,416 |
| 5 | 0.71 | 0.88 | 0.79 | 79,479 |

### Key Observations

- Rating 5 achieved the highest recall.
- Ratings 2, 3, and 4 remained difficult to classify.
- Balanced class weights improved minority-class recognition compared with the original model.
- Class imbalance significantly affected overall model performance.

---

##  Evaluation Metrics

### Accuracy

Measures the proportion of correctly classified samples.

### Precision

Measures how many predictions assigned to a particular rating were correct.

### Recall

Measures how many actual samples belonging to a rating class were correctly identified.

### Macro F1 Score

Calculates the unweighted average F1 score across all classes.

This metric is particularly useful when evaluating imbalanced classification problems.

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted ratings.

### Root Mean Squared Error (RMSE)

Measures prediction error while assigning greater penalties to large deviations.

---

##  Streamlit Web Application

The project includes an interactive web application developed using Streamlit.

### Application Features

- User-friendly interface
- Text input for tags and descriptions
- Rating prediction from 1 to 5
- Visual representation using star ratings
- Prediction probability visualization
- Model information section

### Example Input

```text
action adventure beauty science fiction
```

### Example Output

```text
Predicted Rating: 4/5

⭐⭐⭐⭐
```

*The output above is illustrative. Actual predictions depend on the trained model.*

---

## 📂 Project Structure

```text
Rating-Prediction/
│
├── app.py
├── rating_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
├── README.md
└── sentiment_analysis.ipynb
```

---

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone amazon_reviews_sentiment_analysis
```

### 2. Navigate to the Project Directory

```bash
cd Rating-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

---

## 📦 Requirements

```text
streamlit
scikit-learn
pandas
numpy
scipy
joblib
```

---

##  Model Serialization

The trained model and TF-IDF vectorizer are saved using Joblib.

These files are loaded into the Streamlit application to make predictions without retraining the model.

---

##  Limitations

### 1. Class Imbalance

The dataset contains substantially more rating-5 samples than other rating classes.

This makes minority-class prediction challenging.

### 2. Limited Input Features

The model relies exclusively on textual tags.

Tags may not fully represent the factors influencing a user's rating.

### 3. Overlapping Text Features

Different rating classes may contain similar words and phrases.

This makes distinguishing ratings difficult.

### 4. Subjective Ratings

Ratings may depend on personal preferences that cannot be inferred from textual tags alone.

### 5. Model Generalization

Predictions may be less reliable for text containing vocabulary or patterns not represented in the training dataset.


---

## 🎯 Key Learnings

Through this project, I gained practical experience in:

- Building an end-to-end NLP machine learning pipeline.
- Converting textual data into numerical features.
- Handling large datasets with sparse feature matrices.
- Training and comparing multiple classification algorithms.
- Addressing imbalanced multiclass classification.
- Evaluating models using multiple performance metrics.
- Performing hyperparameter optimization.
- Understanding the tradeoff between accuracy and macro F1.
- Saving trained models for deployment.
- Developing interactive machine learning applications using Streamlit.

---

##  Author

**Atul Gaurav**

Machine Learning | Data Science 

**Website:** https://atulgaurav.com

---

## ⭐ Support

If you find this project useful, consider giving the repository a star!
