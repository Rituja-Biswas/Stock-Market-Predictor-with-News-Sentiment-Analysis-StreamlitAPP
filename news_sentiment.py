# news_sentiment.py

from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize News API and Sentiment Analyzer
newsapi = NewsApiClient(api_key="17e8f028dca84812ab87ebe7c850cc8a")
analyzer = SentimentIntensityAnalyzer()


def get_news_sentiment(company_name):
    try:
        response = newsapi.get_everything(
            q=company_name,
            language='en',
            sort_by='relevancy',
            page_size=20
        )

        articles = response['articles']
        if len(articles) == 0:
            return 0.0

        total_sentiment = 0
        for article in articles:
            sentiment = analyzer.polarity_scores(article['title'])
            total_sentiment += sentiment['compound']

        return total_sentiment / len(articles)

    except:
        # If API fails, return neutral sentiment
        return 0.0
