# main.py

import numpy as np

from stock_data import get_stock_data
from news_sentiment import get_news_sentiment
from model import preprocess, prepare_lstm_data, build_model, train_model
from visualization import plot_stock_price


# -------------------------------
# Step 1: Get Stock Data
# -------------------------------
ticker = "AAPL"
company_name = "Apple"

stock_data = get_stock_data(ticker)


# -------------------------------
# Step 2: Get News Sentiment
# -------------------------------
sentiment_score = get_news_sentiment(company_name)


# -------------------------------
# Step 3: Preprocess Data
# -------------------------------
stock_data, scaler = preprocess(stock_data, sentiment_score)


# -------------------------------
# Step 4: Prepare LSTM Data
# -------------------------------
X, y = prepare_lstm_data(stock_data)



# Step 5: Build & Train Model

model = build_model()
model = train_model(model, X, y)


# -------------------------------
# Step 6: Make Prediction
# -------------------------------
predicted = model.predict(X)


# -------------------------------
# Step 7: Visualization
# -------------------------------
plot_stock_price(stock_data)

print("Latest Sentiment Score:", sentiment_score)
print("Last Predicted Price (scaled):", predicted[-1][0])
