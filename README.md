# Machine Learning Practice 🚀

A collection of practical Machine Learning implementations using Python and Scikit-learn. This repository contains three hands-on projects covering **K-Nearest Neighbors (KNN) Classification** and **Polynomial Regression**.

Each project is implemented in a Jupyter Notebook and uses its corresponding CSV dataset. The projects demonstrate data loading, feature selection, model training, prediction, visualization, and model evaluation.

---

## 📌 Projects Overview

| No. | Project | Algorithm | Dataset |
|---|---|---|---|
| 1 | KNN Classification | K-Nearest Neighbors | `Social_Network_Ads.csv` |
| 2 | Polynomial Regression | Polynomial Regression (Degree 5) | `Position_Salaries.csv` |
| 3 | Polynomial Regression Project | Polynomial Regression (Degree 2) | `data_2.csv` |

---

## 1. K-Nearest Neighbors (KNN) Classification

**Notebook:** `KNN_Classification.ipynb`  
**Dataset:** `Social_Network_Ads.csv`

### Project Description

This project implements the K-Nearest Neighbors (KNN) classification algorithm using the Social Network Ads dataset.

The objective is to build a classification model that predicts whether a customer will purchase a product based on their age and estimated salary.

### Dataset Information

The dataset contains 400 records and three columns:

| Feature | Description |
|---|---|
| `Age` | Age of the customer |
| `EstimatedSalary` | Estimated salary of the customer |
| `Purchased` | Target variable indicating whether the customer purchased the product (0 or 1) |

- **Input features (X):** Age, EstimatedSalary
- **Target variable (Y):** Purchased

### Implementation Workflow

1. **Importing Libraries:** NumPy, Pandas, Matplotlib, and Scikit-learn are used for data handling, model development, and visualization.
2. **Loading the Dataset:** The CSV file is imported using Pandas.
3. **Separating Features and Target:** Age and EstimatedSalary are selected as input features, while Purchased is selected as the target.
4. **Splitting the Dataset:** The data is divided into training and testing sets using `train_test_split()`, with 25% reserved for testing.
5. **Feature Scaling:** `StandardScaler` is applied to standardize the input features. The scaler is fitted on the training data and then applied to the test data.
6. **Model Training:** A KNN classifier is created with 5 neighbors and the Minkowski distance metric with `p=2` (Euclidean distance).
7. **Prediction:** The trained model predicts whether a customer will purchase a product.
8. **Model Evaluation:** A confusion matrix and accuracy score are used to evaluate the predictions.
9. **Visualization:** A decision-boundary visualization is generated to display the classification regions.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | K-Nearest Neighbors |
| Number of Neighbors (K) | 5 |
| Distance Metric | Minkowski |
| P Value | 2 |
| Test Size | 25% |
| Random State | 0 |
| Feature Scaling | StandardScaler |

### Recorded Result

**Accuracy: 93%**

The notebook's saved output records an accuracy score of 0.93 on the test dataset.

---

**KNN Graphs :**

<img width="588" height="413" alt="image" src="https://github.com/user-attachments/assets/181741cb-9b72-47b3-b363-9298ffacaaf2" />


## 2. Polynomial Regression

**Notebook:** `Poly_regression.ipynb`  
**Dataset:** `Position_Salaries.csv`

### Project Description

This project explores the relationship between job position levels and their corresponding salaries using Linear Regression and Polynomial Regression.

The objective is to understand how polynomial features can help a regression model capture nonlinear relationships that a simple linear model may not represent effectively.

### Dataset Information

The dataset contains 10 records and three columns:

| Column | Description |
|---|---|
| `Position` | Job title or position name |
| `Level` | Numerical representation of the job position |
| `Salary` | Corresponding salary |

The notebook uses the numerical `Level` column as the input feature and `Salary` as the target variable. The `Position` text column is not used for model training.

- **Input feature (X):** Level
- **Target variable (Y):** Salary

### Implementation Workflow

1. **Importing Libraries:** NumPy, Pandas, Matplotlib, and Scikit-learn are imported.
2. **Loading the Dataset:** The position and salary data is loaded from the CSV file.
3. **Selecting Features:** The Level column is selected as the independent variable, and Salary is selected as the dependent variable.
4. **Linear Regression Model:** A basic Linear Regression model is trained as a baseline.
5. **Polynomial Feature Transformation:** `PolynomialFeatures` is used with a polynomial degree of 5 to generate additional features.
6. **Polynomial Regression Model:** A Linear Regression estimator is trained using the transformed polynomial features.
7. **Visualization:** The linear and polynomial regression curves are plotted alongside the original data points.
8. **Prediction:** The notebook accepts a position level from the user and predicts its corresponding salary using the polynomial model.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithms Compared | Linear Regression and Polynomial Regression |
| Polynomial Degree | 5 |
| Input Feature | Level |
| Target Variable | Salary |
| Dataset Records | 10 |

### Key Learning Outcomes

- Understanding the difference between Linear and Polynomial Regression.
- Converting input features into polynomial features.
- Comparing linear and nonlinear regression curves.
- Using a trained regression model to predict salary values.

---

**Polynimial Regression VS Liner Regression :**

**Polynimial Regression :**

<img width="567" height="454" alt="image" src="https://github.com/user-attachments/assets/c49669d7-b62b-4b4a-b097-8a9aa9388b7d" />

**Liner Regression :**

<img width="567" height="454" alt="image" src="https://github.com/user-attachments/assets/5efa2149-52cd-48ec-998c-7d9edd4d4002" />


## 3. Polynomial Regression Project

**Notebook:** `Polynomial_reg_project.ipynb`  
**Dataset:** `data_2.csv`

### Project Description

This project implements Polynomial Regression on a dataset representing the relationship between advertising budget and customer acquisition efficiency.

The objective is to model a nonlinear relationship between advertising expenditure and customer acquisition efficiency using a second-degree polynomial regression model.

### Dataset Information

The dataset contains 30 records and two columns:

| Feature | Description |
|---|---|
| `Advertising_Budget_Thousand_INR` | Advertising budget expressed in thousands of Indian Rupees |
| `Customer_Acquisition_Efficiency` | Customer acquisition efficiency corresponding to the advertising budget |

- **Input feature (X):** Advertising_Budget_Thousand_INR
- **Target variable (Y):** Customer_Acquisition_Efficiency

### Implementation Workflow

1. **Importing Libraries:** NumPy, Pandas, Matplotlib, and Scikit-learn are imported.
2. **Loading the Dataset:** The advertising budget and customer acquisition data is loaded using Pandas.
3. **Selecting Features:** The advertising budget is selected as the independent variable, and customer acquisition efficiency is selected as the dependent variable.
4. **Polynomial Feature Transformation:** `PolynomialFeatures` is configured with degree 2 to transform the input data.
5. **Model Training:** A Linear Regression estimator is trained using the transformed polynomial features.
6. **Visualization:** A scatter plot displays the original observations, while a fitted polynomial curve represents the model's predictions.
7. **User Input Prediction:** The notebook accepts an advertising budget value and uses the trained model to estimate customer acquisition efficiency.
8. **Linear Regression Comparison:** A separate Linear Regression model is also trained and plotted for comparison.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Polynomial Regression |
| Polynomial Degree | 2 |
| Input Feature | Advertising Budget |
| Target Variable | Customer Acquisition Efficiency |
| Dataset Records | 30 |

### Recorded Evaluation Metrics

The notebook's saved output includes the following evaluation values:

| Metric | Recorded Value |
|---|---:|
| R² Score | 0.9355 |
| Mean Absolute Error (MAE) | 0.7754 |
| Root Mean Squared Error (RMSE) | 1.0958 |

These values are included as recorded notebook outputs. The evaluation code and methodology should be checked separately before treating them as a reproducible test-set performance result.

---

**Polynomial Regression :**

<img width="563" height="454" alt="image" src="https://github.com/user-attachments/assets/71b133a9-2ce5-405f-8da2-fec05b4dd23f" />


## 🛠️ Technologies and Libraries

The projects use the following Python libraries and tools:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Writing and executing ML code |
| NumPy | Numerical operations and array handling |
| Pandas | Dataset loading and manipulation |
| Matplotlib | Data visualization and regression plots |
| Scikit-learn | Model training, preprocessing, prediction, and evaluation |

---

## 📂 Repository Structure

All notebooks and their corresponding CSV datasets are stored together in the same directory. There are no separate project folders.

```text
Machine-Learning-Practice/
│
├── KNN_Classification.ipynb
├── Social_Network_Ads.csv
│
├── Poly_regression.ipynb
├── Position_Salaries.csv
│
├── Polynomial_reg_project.ipynb
├── data_2.csv
│
└── README.md
```

---

## ⚙️ Installation and Setup

Follow these steps to run the projects on your local machine.

### Step 1: Clone the Repository

```bash
git clone https://github.com/TEJAS-1403/Machine-Learning-Practice.git
```

### Step 2: Navigate to the Repository

```bash
cd Machine-Learning-Practice
```

### Step 3: Install Required Libraries

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

### Step 4: Launch Jupyter Notebook

```bash
jupyter notebook
```

Open any of the three notebooks and execute the cells to explore the implementations.

**Important:** Keep each CSV dataset in the same directory as its corresponding notebook because the notebooks load the datasets directly by filename.

---

## 🎯 Learning Objectives

Through these implementations, I am developing practical knowledge of:

- Supervised Machine Learning.
- Classification and regression algorithms.
- K-Nearest Neighbors classification.
- Linear and Polynomial Regression.
- Training and testing dataset separation.
- Feature scaling and preprocessing.
- Polynomial feature transformation.
- Model prediction and evaluation.
- Data visualization using Matplotlib.
- Practical implementation of Machine Learning algorithms using Scikit-learn.

---

## 👨‍💻 Author

**Tejas Samore**

B.Tech Computer Science and Engineering (AI & ML)

[GitHub Profile](https://github.com/TEJAS-1403)

---

*This repository is part of my continuous learning journey in Machine Learning. It documents my practical implementations, experiments, and progress as I strengthen my understanding of Machine Learning algorithms.*
