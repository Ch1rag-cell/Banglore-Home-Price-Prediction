import streamlit as st
import pickle
import json
import numpy as np

# Load the trained model
with open('banglore_home_prices_model.pickle', 'rb') as f:
    model = pickle.load(f)

# Load column data
with open('columns.json', 'r') as f:
    data_columns = json.load(f)['data_columns']

locations = [col for col in data_columns if col not in ['total_sqft', 'bath', 'bhk']]

# Streamlit UI
st.title("🏠 Bangalore Home Price Prediction App")

# User Inputs
location = st.selectbox("Select Location", sorted(locations))
sqft = st.number_input("Total Square Feet", min_value=300, max_value=10000, step=10)

# Changed from sliders to select boxes
bath = st.selectbox("Number of Bathrooms", list(range(1, 11)))
bhk = st.selectbox("Number of Bedrooms (BHK)", list(range(1, 11)))

if st.button("Predict Price"):
    try:
        loc_index = data_columns.index(location.lower())
    except ValueError:
        loc_index = -1

    x = np.zeros(len(data_columns))
    x[0] = sqft
    x[1] = bath
    x[2] = bhk
    if loc_index >= 0:
        x[loc_index] = 1

    predicted_price = model.predict([x])[0]
    st.success(f"🏷 Estimated Price: ₹ {predicted_price:,.2f} Lakhs")
