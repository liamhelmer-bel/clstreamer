"""Small supervised sequence baseline with a training-only event vocabulary."""
import json
import time

import numpy as np
import torch
from torch import nn

from .temporal_data import RUN


class EventGRU(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, 32, padding_idx=0)
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, tokens, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(self.embedding(tokens), lengths.cpu(),
                                                   batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.head(hidden[-1]).squeeze(-1)


def tokenize(sequences, vocabulary):
    items = [[vocabulary.get(t, 1) for t in s.split()] for s in sequences]
    lengths = torch.tensor([len(x) for x in items])
    values = torch.zeros((len(items), max(lengths).item()), dtype=torch.long)
    for i, item in enumerate(items):
        values[i, :len(item)] = torch.tensor(item)
    return values, lengths


def probabilities(model, sequences, vocabulary):
    tokens, lengths = tokenize(sequences, vocabulary)
    with torch.inference_mode():
        return torch.sigmoid(model(tokens, lengths)).numpy()


def train_gru(frame):
    from .temporal_benchmark import choose_threshold, finish, fit_weights, masks
    torch.set_num_threads(4)
    torch.manual_seed(42)
    train, _ = masks(frame)
    vocab = {t: i+2 for i, t in enumerate(sorted({t for s in frame.sequence[train] for t in s.split()}))}
    model = EventGRU(len(vocab)+2)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    tokens, lengths = tokenize(frame.sequence.tolist(), vocab)
    indices = np.flatnonzero(train)
    y = torch.tensor(frame.label.to_numpy(), dtype=torch.float32)
    weights = np.zeros(len(frame), dtype=np.float32)
    weights[train] = fit_weights(frame[train])
    labels = frame.label.to_numpy()
    prevalence = labels[train].mean()
    weights[train] *= np.where(labels[train] == 1, .5/prevalence, .5/(1-prevalence))
    weights = torch.tensor(weights)
    rng, candidates, best = np.random.default_rng(42), [], None
    start = time.perf_counter()
    for epoch in range(1, 21):
        model.train()
        order = rng.permutation(indices)
        for offset in range(0, len(order), 64):
            batch = order[offset:offset+64]
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(tokens[batch], lengths[batch]), y[batch], reduction='none')
            (loss * weights[batch]).mean().backward()
            optimizer.step()
        if epoch not in [5, 10, 20]:
            continue
        model.eval()
        p = probabilities(model, frame.sequence.tolist(), vocab)
        threshold, score = choose_threshold(frame, p)
        spec = {'state': model.state_dict(), 'vocabulary': vocab, 'threshold': threshold, 'epoch': epoch}
        torch.save(spec, RUN / 'artifacts' / f'gru_epoch{epoch}.pt')
        np.savez_compressed(RUN / 'candidates' / f'gru_epoch{epoch}.npz', probability=p)
        candidates.append({'epoch':epoch,'threshold':threshold,'validation_macro_f1':score})
        if best is None or score > best['score']:
            best = {'p':p,'threshold':threshold,'score':score,'epoch':epoch}
    (RUN/'candidates/gru.json').write_text(json.dumps(candidates,indent=2))
    finish('gru',frame,best['p'],best['threshold'],{'epoch':best['epoch'],'vocabulary':len(vocab)},time.perf_counter()-start)
