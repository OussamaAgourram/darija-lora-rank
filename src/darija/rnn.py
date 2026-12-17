"""Recurrent baselines trained on Darija (run 1 cell "Baselines", identical in run 2).

MYC-LSTM: re-implementation of the LSTM of the MYC corpus paper (Jbel et al.): MYC normalisation and Darija stop words,
word2vec embeddings (100-d, skip-gram) trained on unlabelled comments of the same task (never on a test comment),
one LSTM layer (128 units), dropout 0.3, linear layer. char-BiLSTM: character embeddings (64-d), bidirectional LSTM
(128 units per direction), masked max-pooling over time, dropout 0.3, linear layer. Both: Adam, batch 64,
early stopping on validation macro-F1 (patience 4, at most 20 epochs).
"""
import time
import numpy as np, pandas as pd, torch
from .config import *
from .state import S
from .text import myc_tokens, strip_emoji
from .datasets import get_cls_data
import torch.nn as nn
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
try:
    from gensim.models import Word2Vec; HAVE_W2V = True
except Exception as e:
    HAVE_W2V = False; print("gensim not available, MYC-LSTM embeddings start random:", e)

class WordLSTM(nn.Module):
    def __init__(self, emb_matrix, n_cls, hidden=128, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_matrix, dtype=torch.float), freeze=False, padding_idx=0)
        self.rnn = nn.LSTM(emb_matrix.shape[1], hidden, batch_first=True)
        self.drop = nn.Dropout(dropout); self.out = nn.Linear(hidden, n_cls)
    def forward(self, x, lens):
        packed = nn.utils.rnn.pack_padded_sequence(self.drop(self.emb(x)), lens.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)
        return self.out(self.drop(h[-1]))

class CharBiLSTM(nn.Module):
    def __init__(self, vocab, n_cls, emb=64, hidden=128, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.rnn = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout); self.out = nn.Linear(2 * hidden, n_cls)
    def forward(self, x, lens):
        packed = nn.utils.rnn.pack_padded_sequence(self.drop(self.emb(x)), lens.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
        h = h.masked_fill((x == 0).unsqueeze(-1), -1e9)
        return self.out(self.drop(h.max(dim=1).values))

def to_ids(seqs, vocab, max_len=200):             # 0 = padding, 1 = unknown
    ids = [[vocab.get(s, 1) for s in q[:max_len]] or [1] for q in seqs]
    lens = torch.tensor([len(i) for i in ids]); X = torch.zeros(len(ids), int(lens.max()), dtype=torch.long)
    for k, i in enumerate(ids): X[k, :len(i)] = torch.tensor(i)
    return X.to(DEVICE), lens

_W2V = {}
def w2v_for(task, emoji):
    """word2vec on unlabelled Darija text of the task, never on a test text"""
    if (task, emoji) not in _W2V:
        if task == "myc":
            texts = S.d.text[~S.d.text.isin(S.test_texts_all)]
            if emoji == "removed": texts = texts.map(strip_emoji)
        else:
            texts = S.atl_pool.text
        sents = [myc_tokens(t) for t in texts]
        _W2V[(task, emoji)] = Word2Vec(sents, vector_size=100, window=5, min_count=2, sg=1, epochs=10, seed=SEED, workers=2) if HAVE_W2V else None
    return _W2V[(task, emoji)]

def run_rnn(arch, task="myc", train_script="arabic", emoji="kept", seed=SEED, n_train=None, max_epochs=20, patience=4):
    key = f"{arch}|{task}|{train_script}|{emoji}|n{n_train}|s{seed}"
    if S.RNN.has(key): return
    tr, tests, n_cls = get_cls_data(task, train_script, emoji, n_train)
    seed_all(seed)
    fit, val = train_test_split(tr, test_size=0.1, stratify=tr.label, random_state=seed)
    if arch == "MYC-LSTM":
        prep = myc_tokens; w2v = w2v_for(task, emoji)
        words = Counter(w for t in fit.text for w in prep(t))
        vocab_list = [w for w, n in words.items() if n >= 2 or (w2v is not None and w in w2v.wv)]
        vocab = {w: i + 2 for i, w in enumerate(vocab_list)}
        E = np.random.RandomState(seed).normal(0, 0.1, (len(vocab) + 2, 100)); E[0] = 0
        n_pre = 0
        for w, i in vocab.items():
            if w2v is not None and w in w2v.wv: E[i] = w2v.wv[w]; n_pre += 1
        model = WordLSTM(E, n_cls).to(DEVICE)
    else:
        prep = lambda t: list(t.lower()); n_pre = 0
        chars = Counter(ch for t in fit.text for ch in prep(t))
        vocab = {c: i + 2 for i, c in enumerate(c for c, n in chars.items() if n >= 2)}
        model = CharBiLSTM(len(vocab) + 2, n_cls).to(DEVICE)
    enc = lambda frame: [prep(t) for t in frame.text]
    fit_x, fit_y, val_x = enc(fit), fit.label.values, enc(val)
    @torch.no_grad()
    def predict(seqs):
        model.eval(); out = []
        for i in range(0, len(seqs), 256):
            X, L = to_ids(seqs[i:i + 256], vocab); out += model(X, L).argmax(-1).tolist()
        return out
    opt = torch.optim.Adam(model.parameters(), lr=2e-3 if arch == "char-BiLSTM" else 1e-3)
    best, best_state, best_ep, bad, t0 = -1, None, 0, 0, time.time()
    for ep in range(max_epochs):
        model.train(); perm = np.random.permutation(len(fit_x))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]; X, L = to_ids([fit_x[j] for j in idx], vocab)
            loss = nn.functional.cross_entropy(model(X, L), torch.tensor(fit_y[idx]).to(DEVICE))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        f = f1_score(val.label, predict(val_x), average="macro")
        if f > best: best, best_ep, bad, best_state = f, ep + 1, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state); tt = time.time() - t0; rows, msg = [], []
    for name, te in tests.items():
        seqs = enc(te); p = predict(seqs)
        unk = float(np.mean([vocab.get(s, 1) == 1 for q in seqs for s in q])) if seqs else float("nan")
        f1 = f1_score(te.label, p, average="macro"); msg.append(f"{name} F1 {f1:.3f}")
        rows.append(dict(key=key, status="ok", arch=arch, task=task, train_script=train_script, test_set=name, emoji=emoji, seed=seed,
                         n_train=len(tr), acc=round(accuracy_score(te.label, p), 4), macro_f1=round(f1, 4), best_epoch=best_ep,
                         train_time_s=round(tt, 1), params=sum(q.numel() for q in model.parameters()), unknown_share=round(unk, 3),
                         pretrained_vectors=n_pre))
    S.RNN.add(rows)
    print(f"{arch:11s} {task:7s} train={train_script:6s} {emoji:7s} n={len(tr):4d} seed={seed:<2d} | epoch {best_ep:2d} | " + " | ".join(msg) + f" | {tt:3.0f}s")
