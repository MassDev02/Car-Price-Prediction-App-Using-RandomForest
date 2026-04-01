import streamlit as st
import numpy as np
import joblib
import pandas as pd

# Charger
pipeline = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")

st.title("Car Price Prediction")
st.header("Now that we have switch from the linear regression model to Randomforest our model has an R2 of 73% which is pretty good for the car price prediction")


# Inputs utilisateur
engine = st.number_input("Engine volume")
mileage = st.number_input("Mileage")
cylinders = st.number_input("Cylinders")
year = st.number_input("Production year")
levy = st.number_input("Levy")
airbags = st.number_input("Airbags")

fuel = st.selectbox("Fuel type", ["Petrol", "Diesel", "Hybrid"])
gear = st.selectbox("Gear box type", ["Manual", "Automatic"])

# Bouton
if st.button("Predict"):

    # 🔹 créer dataframe vide
    input_data = pd.DataFrame(columns=columns)
    input_data.loc[0] = 0

    # 🔹 remplir valeurs numériques
    input_data.at[0, "Engine volume"] = engine
    input_data.at[0, "Mileage"] = mileage
    input_data.at[0, "Cylinders"] = cylinders
    input_data.at[0, "Prod. year"] = year
    input_data.at[0, "Levy"] = levy
    input_data.at[0, "Airbags"] = airbags

    # 🔹 gérer get_dummies
    fuel_col = f"Fuel type_{fuel}"
    gear_col = f"Gear box type_{gear}"

    if fuel_col in input_data.columns:
        input_data.at[0, fuel_col] = 1

    if gear_col in input_data.columns:
        input_data.at[0, gear_col] = 1


    # 🔹 prédiction
    prediction = pipeline.predict(input_data)

    st.success(f"Estimated Price: {prediction[0]:,.2f}")
