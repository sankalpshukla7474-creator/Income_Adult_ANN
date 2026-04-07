```markdown
# Income Prediction using Artificial Neural Networks (ANN)

## Project Overview
This project focuses on building and optimizing an Artificial Neural Network (ANN) to predict whether an individual's income exceeds $50K based on various demographic and employment-related features. The Adult Income Dataset from the UCI Machine Learning Repository is used for this classification task. The notebook demonstrates data preprocessing, initial model training, hyperparameter tuning using KerasTuner, and analysis of model performance with different thresholds.

## Dataset
The dataset used is the "Adult Income Dataset" sourced from the UCI Machine Learning Repository. It contains 14 features and a target variable indicating income level (<=50K or >50K).

**Original Source**: [UCI Machine Learning Repository - Adult Dataset](https://archive.ics.uci.edu/ml/datasets/Adult)

### Features:
*   `age`: continuous
*   `workclass`: Private, Self-emp-not-inc, Self-emp-inc, Federal-gov, Local-gov, State-gov, Without-pay, Never-worked.
*   `fnlwgt`: continuous. Final weight, the number of people the census estimates that the entry represents.
*   `education`: Bachelors, Some-college, 11th, HS-grad, Prof-school, Assoc-acdm, Assoc-voc, 9th, 7th-8th, 12th, Masters, 1st-4th, 10th, Doctorate, 5th-6th, Preschool.
*   `education-num`: continuous. Number of years of education.
*   `marital-status`: Married-civ-spouse, Divorced, Never-married, Separated, Widowed, Married-spouse-absent, Married-AF-spouse.
*   `occupation`: Tech-support, Craft-repair, Other-service, Sales, Exec-managerial, Prof-specialty, Handlers-cleaners, Machine-op-inspct, Adm-clerical, Farming-fishing, Transport-moving, Priv-house-serv, Protective-serv, Armed-Forces.
*   `relationship`: Wife, Own-child, Husband, Not-in-family, Other-relative, Unmarried.
*   `race`: White, Asian-Pac-Islander, Amer-Indian-Eskimo, Other, Black.
*   `sex`: Female, Male.
*   `capital-gain`: continuous.
*   `capital-loss`: continuous.
*   `hours-per-week`: continuous.
*   `native-country`: United-States, Cambodia, England, Puerto-Rico, Canada, Germany, Outlying-US(Guam-USVI-etc), India, Japan, Greece, South, China, Cuba, Iran, Honduras, Philippines, Italy, Poland, Jamaica, Vietnam, Mexico, Portugal, Ireland, France, Dominican-Republic, Laos, Ecuador, Taiwan, Haiti, Columbia, Hungary, Guatemala, Nicaragua, Scotland, Thailand, Yugoslavia, El-Salvador, Trinadad&Tobago, Peru, Hong, Holand-Netherlands.

### Target Variable:
*   `income`: <=50K, >50K

## Methodology

### 1. Data Loading and Initial Exploration
-   The dataset is loaded into a pandas DataFrame.
-   Initial checks for `shape`, `head()`, and `isnull().sum()` are performed to understand data structure and identify missing values.
-   Unique values for each column are printed to inspect categorical features.

### 2. Data Preprocessing
-   **Handling Missing Values**: Missing values, represented as ' ?', are replaced with `np.nan` and then imputed with 'Unknown' for categorical columns (`workclass`, `occupation`, `native-country`).
-   **Feature Dropping**: The `fnlwgt` (final weight) and `education` columns are dropped as they are either not directly relevant for individual income prediction or redundant with `education-num`.
-   **Target Variable Encoding**: The `income` column is mapped to numerical values (`<=50K` to 0, `>50K` to 1).
-   **One-Hot Encoding**: Categorical features (`workclass`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`) are one-hot encoded using `pd.get_dummies` with `drop_first=True` to avoid multicollinearity.
-   **Data Splitting**: The dataset is split into training (80%) and testing (20%) sets.
-   **Feature Scaling**: Numerical features are scaled using `StandardScaler`.

### 3. Model Building (Initial ANN)
-   A sequential Keras model is constructed with three `Dense` layers, `BatchNormalization`, and `Dropout` layers to prevent overfitting. L2 regularization is also applied.
-   The model is compiled with the Adam optimizer, `binary_crossentropy` loss, and `accuracy` as the metric.
-   The model is trained for 10 epochs with a batch size of 32, using a `validation_split` of 0.2 and `class_weight={0:1, 1:2}` to address potential class imbalance.

### 4. Model Evaluation and Threshold Tuning
-   The initial model's performance is evaluated using `confusion_matrix` and `classification_report`.
-   Training and validation accuracy/loss plots are generated to visualize learning progress.
-   A custom threshold tuning process is implemented to find the optimal prediction threshold (beyond the default 0.5) to maximize recall for the `>50K` class.

### 5. Hyperparameter Tuning with KerasTuner
-   A `build_model` function is defined to allow KerasTuner to search for the optimal number of layers (1-3), units per layer (32-256), and dropout rates (0.2-0.5).
-   `kt.RandomSearch` is used with `val_accuracy` as the objective and `max_trials=50`.
-   The best model and its hyperparameters are retrieved and re-trained for 10 epochs.

### 6. Feature Importance Analysis (by omission)
-   A helper function `evaluate_without_feature` is created to retrain and evaluate the model by systematically removing one feature at a time. This helps to understand the impact of each feature on the model's accuracy.

### 7. Gradient Analysis
-   Gradient norms for each layer are calculated and plotted to observe potential vanishing or exploding gradient issues, providing insights into model stability during training.

## Results and Conclusion
The initial model achieved a reasonable accuracy, but adjusting the prediction threshold significantly improved the recall for the `>50K` class, which is crucial for identifying individuals with higher incomes. Hyperparameter tuning with KerasTuner further optimized the model architecture, potentially leading to better generalization. Gradient analysis provides a diagnostic tool for understanding the training dynamics of the neural network.

## Usage
To run this notebook:
1.  Open it in Google Colab.
2.  Run all cells sequentially.
3.  Ensure all necessary Python libraries (pandas, numpy, scikit-learn, tensorflow, keras-tuner, matplotlib, seaborn) are installed (they are typically pre-installed in Colab or installed via `!pip install` commands within the notebook).

## Dependencies
-   `pandas`
-   `numpy`
-   `scikit-learn`
-   `tensorflow`
-   `keras-tuner`
-   `matplotlib`
-   `seaborn`

```
