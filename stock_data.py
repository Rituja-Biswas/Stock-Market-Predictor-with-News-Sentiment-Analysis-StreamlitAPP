# stock_data.py

import yfinance as yf
import pandas as pd
from datetime import datetime


def get_stock_data(ticker):
    """
    Fetch historical stock data using yfinance
    """
    start_date = "2020-01-01"
    end_date = datetime.now().strftime("%Y-%m-%d")

    # Download stock data
    stock = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        progress=False
    )

    # Keep only required column
    stock = stock[['Close']]

    # Reset index to make Date a column
    stock.reset_index(inplace=True)

    return stock
