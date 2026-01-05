# model.py

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense


# --------------------------------
# Preprocess Data
# --------------------------------
def preprocess(stock_data, sentiment):
    """
    Scales stock prices and adds sentiment feature
    """
    scaler = MinMaxScaler()

    # Scale Close price
    stock_data['Close'] = scaler.fit_transform(
        stock_data[['Close']]
    )

    # Add sentiment as a new column
    stock_data['Sentiment'] = sentiment

    return stock_data, scaler


# --------------------------------
# Prepare LSTM Input
# --------------------------------
def prepare_lstm_data(stock_data):
    """
    Convert dataframe to LSTM compatible format
    """
    X = np.array(
        stock_data[['Close', 'Sentiment']]
    ).reshape(-1, 1, 2)

    y = stock_data['Close'].values

    return X, y


# --------------------------------
# Build LSTM Model
# --------------------------------
def build_model():
    """
    Build a simple LSTM model
    """
    model = Sequential()
    model.add(
        LSTM(
            50,
            input_shape=(1, 2),
            return_sequences=False
        )
    )
    model.add(Dense(1))

    model.compile(
        optimizer='adam',
        loss='mean_squared_error'
    )

    return model


# --------------------------------
# Train Model
# --------------------------------
def train_model(model, X, y):
    """
    Train the LSTM model
    """
    model.fit(
        X,
        y,
        epochs=10,
        batch_size=1,
        verbose=1
    )

    return model
