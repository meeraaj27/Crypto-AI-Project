import streamlit as st
import pandas as pd
import pickle

st.write("App started successfully") 

st.title("💰 Crypto Price Prediction App")

# Load trained model
import os

if os.path.exists("model.pkl"):
    model = pickle.load(open("model.pkl", "rb"))
    st.write("Model loaded successfully")
else:
    st.error("Model file not found!")

st.header("Enter Crypto Details")

open_price = st.number_input("Open Price")
high_price = st.number_input("High Price")
low_price = st.number_input("Low Price")
volume = st.number_input("Volume USDT")
prev_close = st.number_input("Previous Close Price")

if st.button("Predict"):

    input_data = pd.DataFrame([[open_price, high_price, low_price, volume, prev_close]],
                             columns=['open', 'high', 'low', 'Volume USDT', 'prev_close'])

    prediction = model.predict(input_data)

    st.success(f"Predicted Close Price: {prediction[0]}")