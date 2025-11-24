import torch
import torch.nn as nn
from transformers import RobertaModel

class RoBERTa_CNN_GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained("roberta-base")
        self.conv = nn.Conv1d(768, 128, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(128, 2)

    def forward(self, input_ids, attention_mask, labels=None):
        x = self.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = self.relu(x)
        x = x.permute(0, 2, 1)
        x, _ = self.gru(x)

        x = x[:, -1, :]  

        logits = self.fc(x)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        return {"loss": loss, "logits": logits}
