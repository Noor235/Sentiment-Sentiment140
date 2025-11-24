import pandas as pd
import re

INPUT_FILE = "sentiment140.csv"   
OUTPUT_FILE = "cleaned_sentiment140.csv"

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)       # remove links
    text = re.sub(r"@\w+", " ", text)                 # remove mentions
    text = re.sub(r"#\w+", " ", text)                 # remove hashtags
    text = re.sub(r"[^a-zA-Z\s]", " ", text)          # remove numbers/punctuation/emojis
    text = re.sub(r"\s+", " ", text)                  # normalize spaces
    return text.strip()

print("Loading Sentiment140...")
df = pd.read_csv(
    INPUT_FILE,
    encoding="latin-1",
    header=None,
    names=["sentiment", "id", "date", "query", "user", "text"]
)
df = df.sample(100000, random_state=42)


print("Original shape:", df.shape)


df = df[["sentiment", "text"]]


df["sentiment"] = df["sentiment"].replace({4: 1})


df["text"] = df["text"].apply(clean_text)

print("Saving cleaned dataset...")
df.to_csv(OUTPUT_FILE, index=False)

print("Done. Saved:", OUTPUT_FILE)