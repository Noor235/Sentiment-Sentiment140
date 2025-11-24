import transformers
transformers.logging.set_verbosity_error()

import torch
from safetensors.torch import safe_open
from datasets import load_from_disk
from transformers import AutoTokenizer
from model_def import RoBERTa_CNN_GRU
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


model_path = "sentiment140_cnn_gru_model"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = RoBERTa_CNN_GRU()
model.to(device)


state = {}
with safe_open(f"{model_path}/model.safetensors", framework="pt") as f:
    for key in f.keys():
        state[key] = f.get_tensor(key)

filtered_state = {k: v for k, v in state.items() if "fc" not in k}
model.load_state_dict(filtered_state, strict=False)

model.eval()

tokenizer = AutoTokenizer.from_pretrained("roberta-base")

dataset = load_from_disk("sentiment140_tokenized")
test_ds = dataset["test"]

all_preds = []
all_labels = []
all_texts = []

batch_size = 32


for i in range(0, len(test_ds), batch_size):
    batch = test_ds[i:i + batch_size]

    texts = batch["text"]
    labels = batch["label"]


    tok = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt"
    )

    input_ids = tok["input_ids"].to(device)
    attention_mask = tok["attention_mask"].to(device)
    labels_tensor = torch.tensor(labels).to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = torch.argmax(outputs["logits"], dim=1)

    all_preds.extend(preds.cpu().tolist())
    all_labels.extend(labels)
    all_texts.extend(texts)


acc = accuracy_score(all_labels, all_preds)
p, r, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="weighted")

print("Accuracy:", round(acc, 4))
print("Precision:", round(p, 4))
print("Recall:", round(r, 4))
print("F1 Score:", round(f1, 4))


wrong = []

for text, true, pred in zip(all_texts, all_labels, all_preds):
    if true != pred:
        wrong.append((text, true, pred))

print("\n===== Sentiment140 ERROR ANALYSIS (first 10 errors) =====\n")

for i in range(min(10, len(wrong))):
    print(f"Error {i+1}:")
    print("Text:", wrong[i][0])
    print("True label:", wrong[i][1])
    print("Predicted:", wrong[i][2])
    print("--------------------------------\n")
