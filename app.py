import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

st.title("Football Player Value Prediction (LSTM)")

# Load dataset
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    st.write("### Raw Data", df.head())

    features = ["overall", "potential", "pace", "shooting", "passing"]
    target = "value_eur"

    if all(feature in df.columns for feature in features + [target]):
        
        # Preprocessing
        df = df.dropna(subset=[target])
        df[features] = df[features].fillna(df[features].mean())

        scaler = MinMaxScaler()
        df[features] = scaler.fit_transform(df[features])
        df["value_eur_log"] = np.log1p(df["value_eur"])

        # Prepare data for LSTM
        X = df[features].values
        y = df["value_eur_log"].values

        X_lstm = []
        y_lstm = []

        window_size = 10  # Example window size
        for i in range(len(X) - window_size):
            X_lstm.append(X[i:i+window_size])
            y_lstm.append(y[i+window_size])

        X_lstm, y_lstm = np.array(X_lstm), np.array(y_lstm)

        st.write(f"### Shape of LSTM Input: {X_lstm.shape}")

        # Build LSTM model
        model = Sequential()
        model.add(LSTM(50, return_sequences=True, input_shape=(X_lstm.shape[1], X_lstm.shape[2])))
        model.add(Dropout(0.2))
        model.add(LSTM(50))
        model.add(Dropout(0.2))
        model.add(Dense(1))

        model.compile(optimizer='adam', loss='mse')

        if st.button("Train Model"):
            with st.spinner("Training..."):
                history = model.fit(X_lstm, y_lstm, epochs=20, batch_size=32, verbose=0)
            
            st.success("Model Trained!")

            # Plot loss
            st.line_chart(history.history['loss'])

        # Save model option
        if st.button("Save Model"):
            model.save("player_value_model.h5")
            st.success("Model saved as player_value_model.h5")

    else:
        st.error(f"Dataset must contain columns: {features + [target]}")
else:
    st.info("Upload a CSV file to get started.")
