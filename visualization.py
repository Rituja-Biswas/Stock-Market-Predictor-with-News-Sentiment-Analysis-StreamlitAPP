# visualization.py

import matplotlib.pyplot as plt
import seaborn as sns


def plot_stock_price(stock_data):
    """
    Plot historical stock closing prices
    """

    # Convert Close column to 1D
    close_prices = stock_data['Close'].values.flatten()

    plt.figure(figsize=(10, 5))
    sns.lineplot(
        x=stock_data['Date'],
        y=close_prices
    )
    plt.title("Stock Closing Price Trend (Scaled)")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
