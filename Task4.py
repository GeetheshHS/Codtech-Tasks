# TASK 4: SENTIMENT ANALYSIS (NLP)


# Import libraries
import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt


# STEP 1: LOAD DATA

df = pd.read_csv("reviews.csv")

print("Dataset Preview:")
print(df.head())


# STEP 2: DATA PREPROCESSING

# Handle missing values and convert to string
df["text"] = df["text"].fillna("").astype(str)


df["text"] = df["text"].str.lower()


# STEP 3: SENTIMENT FUNCTION

def get_sentiment(text):
    text = str(text)  # Ensure text is string
    analysis = TextBlob(text)
    score = analysis.sentiment.polarity
    
    if score > 0:
        return "Positive"
    elif score < 0:
        return "Negative"
    else:
        return "Neutral"


# Apply sentiment analysis
df["sentiment"] = df["text"].apply(get_sentiment)



# STEP 4: RESULTS

print("\nSentiment Results:")
print(df)


# STEP 5: ANALYSIS

sentiment_counts = df["sentiment"].value_counts()

print("\nSentiment Distribution:")
print(sentiment_counts)


# STEP 6: VISUALIZATION

plt.figure()

sentiment_counts.plot(kind='bar')

plt.title("Sentiment Analysis Results")
plt.xlabel("Sentiment")
plt.ylabel("Count")

plt.xticks(rotation=0)

plt.show()


