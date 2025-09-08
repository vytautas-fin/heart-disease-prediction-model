
# 10-Year Coronary Heart Disease (CHD) Risk Prediction
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Machine learning](https://img.shields.io/badge/Machine_Learning-0078D4?style=for-the-badge)
![Classification](https://img.shields.io/badge/Classification-C24945?style=for-the-badge)

*An end-to-end machine learning project to predict the 10-year risk of coronary heart disease. This project follows a robust, methodologically-sound workflow, focusing on handling class imbalance and optimizing for clinically relevant metrics.*

## 🔗 Quick Links

* ➡️ **View the Jupyter Notebook on GitHub**: [chd-risk-prediction-logit.ipynb](https://github.com/vytautas-fin/heart-disease-prediction-model/blob/main/chd-risk-prediction-logit.ipynb)
* 💾 **Dataset Source on Kaggle**: [Framingham Heart Study Dataset](https://www.kaggle.com/datasets/noeyislearning/framingham-heart-study/data)

## 🫀 Clinical Problem & Objectives

Cardiovascular diseases are a leading cause of death globally, but early identification of at-risk individuals can lead to preventative care and save lives. The primary challenge in building a predictive model for this task is the severe **class imbalance** in the data - the number of healthy patients far outweighs the number of at-risk patients. A standard model will learn to ignore the rare, at-risk class, making it clinically useless.

The primary objectives of this project are to:

* **Address Class Imbalance:** Systematically test and implement techniques to force the model to prioritize the minority (at-risk) class.
* **Build a Robust Preprocessing Pipeline:** Construct a Scikit-Learn pipeline to automate all data preparation steps, including imputation, selective log transformation, outlier capping, and encoding.
* **Perform Data-Driven Feature Selection:** Use Recursive Feature Elimination with Cross-Validation (RFECV) to identify the most predictive risk factors.
* **Optimize for Clinical Utility:** Tune the model's decision threshold to maximize the **F2-Score**, a metric that weighs recall (finding at-risk patients) twice as heavily as precision.

## 📘 Project Overview

This project successfully develops a balanced, feature-selected Logistic Regression model to act as an effective screening tool for CHD risk. Through a series of controlled experiments, the project demonstrates how to systematically overcome the challenge of class imbalance, transforming a biased baseline model into a clinically useful predictor. The final model is evaluated on its ability to identify at-risk patients, using **Recall** and the **F2-Score** as the primary performance metrics.

## 📈 Model Performance & Conclusions

The following table summarizes the performance of each model experiment on the unseen test set. The progression clearly demonstrates the impact of addressing class imbalance and performing threshold tuning to optimize for the clinical goal of high recall.

| Metric | Baseline Model <br> (Experiment 1) | Balanced Model <br> (Experiment 2) | Feature-Selected <br> (Experiment 3) | **Final Tuned Model** |
| :--- | :--- | :--- | :--- | :--- |
| **Parameters** | All features, <br> imbalanced | All features, <br> `class_weight` | 10 features, <br> `class_weight` | 10 features, <br> `class_weight` |
| **Threshold** | 0.500 | 0.500 | 0.500 | **0.377** (F2-Optimized) |
| --- | --- | --- | --- | --- |
| **Recall (Sensitivity)** | 0.054 | 0.589 | 0.574 | **0.798** |
| **F2-Score** | 0.066 | 0.464 | 0.456 | **0.526** |
| **F1-Score** | 0.097 | 0.352 | 0.348 | 0.348 |
| **Specificity** | 0.987 | 0.684 | 0.691 | 0.499 |
| **Precision** | 0.438 | 0.251 | 0.250 | 0.222 |
| **Accuracy** | 0.846 | 0.670 | 0.673 | 0.545 |
| **ROC-AUC** | 0.693 | 0.692 | 0.694 | 0.694 |


#### Baseline vs. Balanced Model Evaluation

The initial baseline model, trained on the imbalanced data, was not clinically viable, achieving a **Recall of only 5.4%**—meaning it missed over 94% of at-risk patients. By implementing a `class_weight='balanced'` strategy, the model's **Recall skyrocketed by over 990% to 58.9%**, proving the effectiveness of the imbalance-handling technique.

#### Final Model Evaluation

The final, tuned model was built using the 10 most predictive features and a decision threshold optimized to maximize the F2-score on the training set. On the unseen test set, this model achieved a final **Recall (Sensitivity) of 79.8%**.

This means the final model successfully identifies **nearly 80 out of every 100 at-risk patients**, making it a powerful and effective tool for preliminary health screening. The trade-off is a lower specificity (49.9%), which is an acceptable outcome for a screening tool where the priority is to minimize missed cases.

![Final Confusion Matrix](images/confusion-matrix.png)

## 🔬 Methodology

The project followed a structured, multi-experiment machine learning workflow.

1.  **Exploratory Data Analysis (EDA):** All deep analysis was performed **only on the training set** to prevent data leakage. This included univariate analysis (histograms, countplots) and bivariate analysis (boxplots, correlation heatmaps) to understand feature distributions and their relationship with the target variable.

2.  **Preprocessing Pipeline:** A comprehensive Scikit-Learn pipeline was built to automate all data preparation. This involved:
    * **Imputation:** Using `KNNImputer` for numeric features and `SimpleImputer` for categoricals.
    * **Data Transformation:** Applying a `log1p` transform selectively to right-skewed numeric features.
    * **Outlier Capping:** Using `feature-engine`'s `Winsorizer` with the IQR method.
    * **Scaling & Encoding:** Applying `StandardScaler` to all numeric features and `OneHotEncoder` to all categoricals.

3.  **Model Training & Evaluation:** A series of three controlled experiments was conducted:
    * **Experiment 1 (Baseline):** A standard Logistic Regression model trained on the imbalanced data.
    * **Experiment 2 (Balanced):** A Logistic Regression model with `class_weight='balanced'` to address imbalance.
    * **Experiment 3 (Feature Selection):** The balanced model was wrapped in `RFECV` to find the optimal subset of features that maximized the ROC-AUC score during cross-validation.

4.  **Threshold Tuning:** The champion model from Experiment 3 was selected for final tuning. `cross_val_predict` was used to generate unbiased probability predictions on the training set. The decision threshold was then optimized to maximize the **F2-Score**, aligning the model's decision-making with the clinical goal of prioritizing recall.

5.  **Final Evaluation:** The final, tuned model and its optimized threshold were evaluated on the held-out test set to provide a final, unbiased measure of its real-world performance.


## 🚀 Future Improvements

* **Experiment with More Complex Models**: Advanced gradient boosting models such as **XGBoost** or **LightGBM** could be tested to see if they can capture more complex, non-linear relationships in the data and improve the ROC-AUC score.
  * **Systematic Hyperparameter Tuning**: For more complex models like **XGBoost**, performance is highly dependent on hyperparameters. Implement tuning process using `GridSearchCV` or `RandomizedSearchCV`. 

* **Advanced Feature Engineering**: New features could be created, such as **interaction terms** (e.g., `age * sys_bp`) or by **binning** continuous variables like `age` to capture non-linear effects.

* **Alternative Resampling (SMOTE)**: An experiment could be run using SMOTE (Synthetic Minority Over-sampling Technique) instead of `class_weight` to see if a data-level approach to balancing yields better results.

* **Cost-Sensitive Optimization**: If real-world costs could be assigned to false positives and false negatives, the decision threshold could be tuned to **minimize the total expected financial cost**, creating a model that is optimized for direct clinical or business impact.