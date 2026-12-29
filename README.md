# Student Performance Prediction 🎓

A Machine Learning project that predicts students' final academic grades using student-related information and a Random Forest Regression model.

## Project Overview

The goal of this project is to predict a student's final Mathematics grade (G3) based on demographic, social, and academic attributes.

The project uses data preprocessing, exploratory analysis, multiple regression algorithms, model evaluation, and a Streamlit web application.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Streamlit

## Dataset

The project uses the Student Performance Dataset (`student-mat.csv`).

- Total records: 395
- Target variable: G3 (final grade)
- Grade scale: 0–20

## Machine Learning Workflow

1. Data loading
2. Data preprocessing
3. Categorical encoding
4. Exploratory Data Analysis
5. Train-test split
6. Model training
7. Hyperparameter tuning
8. Model evaluation
9. Model saving using Joblib
10. Streamlit application development

## Models Evaluated

- Linear Regression
- K-Nearest Neighbors (KNN)
- Decision Tree Regressor
- Random Forest Regressor

Random Forest was selected as the final model based on its test performance.

## Model Performance

Final Random Forest model evaluation on the test dataset:

| Metric | Score |
|---|---:|
| R² Score | 0.8433 |
| MAE | 1.1222 |
| RMSE | 1.7924 |

## Web Application

The project includes an interactive Streamlit application where users can enter student information and receive a predicted final grade.

## Project Structure

```text
Student-Performance-Prediction/
│
├── app.py
├── student-mat.csv
├── student_performance_model.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run Locally

Clone the repository:

```bash
git clone https://github.com/Malhotravansh26/Student-Performance-Prediction.git
```

Navigate to the project folder:

```bash
cd Student-Performance-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Important Note

The model uses previous academic grades (G1 and G2) as input features. Therefore, the prediction assumes those grades are already available.

The model's performance is based on a relatively small dataset and should not be treated as a definitive assessment of a student's academic ability.

## Author

**Vansh Malhotra**

GitHub: [Malhotravansh26](https://github.com/Malhotravansh26)
## Screenshots

### Student Input Form

![Student Input Form](screenshots/input_form.png)

### Prediction Result

![Prediction Result](screenshots/prediction_result.png)
