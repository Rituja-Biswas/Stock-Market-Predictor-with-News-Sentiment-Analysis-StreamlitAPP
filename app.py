# app.py

import streamlit as st
import numpy as np

from stock_data import get_stock_data
from news_sentiment import get_news_sentiment
from model import preprocess, prepare_lstm_data, build_model, train_model
from visualization import plot_stock_price


# -------------------------------
# Popular Stocks
# -------------------------------
POPULAR_STOCKS = {
    "AAPL": "Apple Inc.",
    "GOOGL": "Alphabet Inc.",
    "MSFT": "Microsoft Corporation",
    "AMZN": "Amazon.com Inc.",
    "TSLA": "Tesla Inc.",
    "META": "Meta Platforms Inc.",
    "NVDA": "NVIDIA Corporation"
}


def interpret_sentiment(score):
    if score >= 0.3:
        return "This stock has **very positive news sentiment**, indicating strong market confidence."
    elif score >= 0.1:
        return "This stock has **moderately good feedback** from recent news."
    elif score > -0.1:
        return "This stock has **neutral sentiment**, with mixed or limited news impact."
    else:
        return "This stock has **negative sentiment**, indicating cautious market perception."


# -------------------------------
# App UI
# -------------------------------
st.title("📈 Stock Market Predictor with News Sentiment")

st.subheader("🔥 Most Searched Stock Tickers")
for ticker, company in POPULAR_STOCKS.items():
    st.write(f"• **{ticker}** — {company}")

st.divider()

ticker = st.text_input("Enter Stock Ticker", "AAPL")
company_name = st.text_input("Enter Company Name", "Apple")

if st.button("Predict Stock"):

    stock_data = get_stock_data(ticker)
    sentiment_score = get_news_sentiment(company_name)

    stock_data, scaler = preprocess(stock_data, sentiment_score)
    X, y = prepare_lstm_data(stock_data)

    model = build_model()
    model = train_model(model, X, y)

    predicted = model.predict(X)

    real_price = scaler.inverse_transform(
        np.array(predicted[-1]).reshape(-1, 1)
    )[0][0]

    st.subheader("📊 Results")

    st.write(f"💰 **Last Predicted Price:** ${real_price:.2f}")

    st.subheader("📰 News Sentiment Analysis")
    st.write(f"**Sentiment Score:** {sentiment_score:.3f}")
    st.write(interpret_sentiment(sentiment_score))

    st.subheader("📉 Stock Price Trend")
    plot_stock_price(stock_data)
    st.pyplot()
