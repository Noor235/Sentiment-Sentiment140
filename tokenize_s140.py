from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
import pandas as pd


df = pd.read_csv("cleaned_sentiment140.csv")


df = df.rename(columns={"sentiment": "label"})


df["text"] = df["text"].astype(str)


df["label"] = df["label"].astype(int)


dataset = Dataset.from_pandas(df)


dataset = dataset.train_test_split(test_size=0.2, seed=42)
train_ds = dataset["train"]
test_ds = dataset["test"]


tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")


def tokenize(batch):
    texts = [str(t) for t in batch["text"]]
    return tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=128
    )



train_ds = train_ds.map(tokenize, batched=True)
test_ds = test_ds.map(tokenize, batched=True)


hf_dataset = DatasetDict({
    "train": train_ds,
    "test": test_ds
})

hf_dataset.save_to_disk("sentiment140_tokenized")

print("Saved → sentiment140_tokenized/")