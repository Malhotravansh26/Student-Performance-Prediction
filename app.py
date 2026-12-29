
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------
# 1. Load trained model
# --------------------------------

artifact = joblib.load("student_performance_model.pkl")

model = artifact["model"]
feature_names = artifact["feature_names"]

# --------------------------------
# 2. Load original dataset
# --------------------------------

df = pd.read_csv("student-mat.csv", sep=";")

# --------------------------------
# 3. Define categorical columns
# --------------------------------

binary_cols = [
    "school", "sex", "address", "famsize", "Pstatus",
    "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic"
]

onehot_cols = [
    "Mjob", "Fjob", "reason", "guardian"
]

# --------------------------------
# 4. Streamlit page
# --------------------------------

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction")

st.write(
    "Predict a student's final grade using a "
    "Machine Learning Random Forest model."
)

st.divider()

st.subheader("Enter Student Details")

user_input = {}

# --------------------------------
# 5. Create input form
# --------------------------------

with st.form("student_form"):

    st.write("Enter the student's information below:")

    for col in df.columns:

        # Target variable should not be included
        if col == "G3":
            continue

        # Categorical columns
        if col in binary_cols or col in onehot_cols:

            options = sorted(
                df[col].dropna().unique().tolist()
            )

            user_input[col] = st.selectbox(
                col,
                options
            )

        # Numerical columns
        else:

            minimum = int(df[col].min())
            maximum = int(df[col].max())
            default = int(df[col].median())

            user_input[col] = st.number_input(
                col,
                min_value=minimum,
                max_value=maximum,
                value=default,
                step=1
            )

    submitted = st.form_submit_button(
        "Predict Final Grade",
        use_container_width=True
    )

# --------------------------------
# 6. Preprocessing and prediction
# --------------------------------

if submitted:

    # Convert user input into DataFrame
    input_df = pd.DataFrame([user_input])

    # Binary encoding
    for col in binary_cols:

        categories = sorted(
            df[col].dropna().unique().tolist()
        )

        mapping = {
            value: index
            for index, value in enumerate(categories)
        }

        input_df[col] = input_df[col].map(mapping)

    # One-hot encoding
    input_df = pd.get_dummies(
        input_df,
        columns=onehot_cols,
        dtype=int
    )

    # Match training feature names and order
    input_df = input_df.reindex(
        columns=feature_names,
        fill_value=0
    )

    # Predict final grade
    prediction = model.predict(input_df)[0]

    # Keep prediction within grade scale
    prediction = np.clip(prediction, 0, 20)

    # --------------------------------
    # 7. Display result
    # --------------------------------

    st.divider()

    st.subheader("Prediction Result")

    st.metric(
        label="Predicted Final Grade",
        value=f"{prediction:.2f} / 20"
    )

    if prediction >= 16:
        st.success("Excellent performance! 🌟")

    elif prediction >= 12:
        st.success("Good performance! 👍")

    elif prediction >= 10:
        st.info("Average performance. Keep improving!")

    else:
        st.warning("Needs improvement. Keep working hard!")

    st.caption(
        "Prediction generated using a trained Random Forest model."
    )
