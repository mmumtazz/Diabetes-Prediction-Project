# Diabetes Prediction Using Machine Learning

A comprehensive analysis and comparison of multiple machine learning models for the multi-class classification of diabetes.

---

## 1. Introduction

### Problem Overview
Diabetes is a chronic health condition affecting millions globally. Early detection is critical to prevent long-term complications, reduce healthcare costs, and improve quality of life. The goal of this project is to develop machine learning models that can accurately classify individuals into **Non-Diabetic**, **Pre-Diabetic**, or **Diabetic** categories using socio-demographic, lifestyle, and health-related data.

### Motivation
According to the WHO, the global diabetes prevalence has nearly doubled in the past three decades. This motivated the use of machine learning to build an automated system that assists in early detection using non-invasive, survey-based features. This project also explores the effect of feature engineering, outlier handling, and data cleaning to boost real-world model performance.

### Real-World Applications
This project has significant real-world relevance for:
*   **Public Health:** Enabling large-scale screening and risk prioritization.
*   **Clinical Decision Support:** Assisting doctors in making faster, data-informed diagnoses.
*   **Personal Health Monitoring:** Allowing individuals to assess their personal risk level.

---

## 2. Problem Definition

The machine learning task is a **multi-class classification problem**. The goal is to predict a person's diabetes status based on 21 health, lifestyle, and demographic features.

-   **Target Variable:** `Diabetes_012`
-   **Classes:**
    -   `0`: Non-Diabetic
    -   `1`: Pre-Diabetic
    -   `2`: Diabetic

### Dataset Summary
The initial dataset contained 253,680 rows and 22 columns.
-   **Class Imbalance:** The dataset was highly imbalanced, with the Pre-Diabetic class being particularly rare.
-   **Data Cleaning:** 23,899 duplicate rows were identified and removed. Outliers in key features like `BMI` and `MentHlth` were capped to reduce distortion while preserving medically significant data.

![Boxplot Before Capping](images/boxplot_before.png)
*A boxplot showing outliers in the original dataset.*

![Boxplot After Capping](images/boxplot_after.png)
*The same features after capping outliers.*

---

## 3. Methodology

### Data Preprocessing
1.  **Duplicate Removal:** All duplicate entries were dropped.
2.  **Outlier Handling:** Outliers were capped using IQR-based boundaries.
3.  **Data Scaling:** `MinMaxScaler` was applied to the training data for models sensitive to feature scale (e.g., Logistic Regression, KNN).
4.  **Imbalance Handling:** The **SMOTE** (Synthetic Minority Over-sampling Technique) was used on the training set to balance the class distribution.

### Feature Engineering & Selection
Several new features were engineered to capture combined effects:
-   `HealthDays` = 30 - (PhysHlth + MentHlth)
-   `Chronic` = HighBP + HighChol + HeartDiseaseorAttack + Stroke
-   `HealthyDiet` = Fruits + Veggies

**Finding:** The best model performance was achieved when retaining **both** the original and the engineered features, as this provided the richest information for the classifiers.

---

## 4. Models and Implementation

Six different classification algorithms were trained and evaluated:
1.  **Logistic Regression** (Baseline)
2.  **Decision Tree**
3.  **Random Forest**
4.  **XGBoost**
5.  **Naive Bayes**
6.  **K-Nearest Neighbors (KNN)**

The project was implemented in Python using Scikit-learn, XGBoost, Pandas, and Imbalanced-learn.

### Final Results
The table below shows the final performance metrics for each model on the cleaned, balanced, and feature-engineered dataset.

| Model               | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| ------------------- | -------- | --------- | ------ | -------- | ------- |
| **XGBoost**         | **0.808**    | **0.804**     | **0.808**  | **0.805**    | **0.802**   |
| Random Forest       | 0.808    | 0.772     | 0.809  | 0.787    | 0.751   |
| Decision Tree       | 0.754    | 0.759     | 0.754  | 0.756    | 0.599   |
| KNN                 | 0.733    | 0.774     | 0.733  | 0.751    | 0.674   |
| Naive Bayes         | 0.637    | 0.808     | 0.637  | 0.699    | 0.750   |
| Logistic Regression | 0.626    | 0.836     | 0.626  | 0.701    | 0.804   |

![Confusion Matrix for XGBoost](images/confusion_matrix.png)
*The confusion matrix for the best-performing model, XGBoost.*

---

## 5. Conclusion

### Key Findings
-   Ensemble models like **XGBoost** and **Random Forest** consistently delivered the best performance, with XGBoost having a slight edge in F1-Score.
-   **Feature engineering** and **removing duplicates** were critical steps for achieving robust and generalizable results.
-   Relying solely on accuracy can be misleading. A detailed look at the confusion matrix and per-class metrics is essential, especially in medical applications where minimizing false negatives is crucial.

### Future Work
-   Explore deep learning models like Deep Neural Networks (DNNs) to capture more complex, non-linear patterns.
-   Implement advanced hyperparameter tuning techniques like Bayesian optimization.
-   Integrate external clinical datasets to enrich the training data further.

---

## How to Run

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/Diabetes-Prediction-Project.git
    cd Diabetes-Prediction-Project
    ```
2.  **Install dependencies:**
    ```bash
    pip install pandas scikit-learn xgboost matplotlib seaborn imbalanced-learn jupyter
    ```
3.  **Download the dataset:**
    Download the dataset from [Kaggle: Diabetes Health Indicators](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) and place the `.csv` file inside the `data/` folder.
4.  **Run Jupyter Notebook:**
    ```bash
    jupyter notebook
    ```
    Then open the `diabetes_prediction_analysis.ipynb` file and run the cells.