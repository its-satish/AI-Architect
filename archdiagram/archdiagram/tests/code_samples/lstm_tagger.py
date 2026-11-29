import torch.nn as nn


class Tagger(nn.Module):
    def __init__(self, vocab=5000, emb=128, hidden=256, tags=17):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(2 * hidden, tags)

    def forward(self, tokens):
        h, _ = self.lstm(self.emb(tokens))
        return self.out(self.drop(h))


model = Tagger()
