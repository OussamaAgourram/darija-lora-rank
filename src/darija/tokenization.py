"""Tokenizers, tokens-per-word cost and the per-dataset maximum input length (run 1, "Tokenizer cost per model" cell)."""
import numpy as np, pandas as pd
from transformers import AutoTokenizer
from .config import *
from .state import S
try:
    from IPython.display import display
except ImportError:
    display = print

_TOK = {}
def get_tok(m):
    if m not in _TOK:
        t = AutoTokenizer.from_pretrained(MODELS[m]["hf"])
        if t.pad_token is None: t.pad_token = t.eos_token
        t.padding_side = "right"; _TOK[m] = t
    return _TOK[m]


def tokenizer_cost(models=(MAIN, SECOND)):
    """Tokens per word for each model and script, on 1,000 random comments per script."""
    df = S.df
    samp = df[df.script.isin(["arabic", "latin"])].groupby("script").sample(1000, random_state=SEED)
    rows = []
    for m in models:
        t = get_tok(m)
        n_tok = [len(t(x, add_special_tokens=False)["input_ids"]) for x in samp.text]
        rows += [dict(model=m, script=s, tokens_per_word=sum(n for n, sc in zip(n_tok, samp.script) if sc == s) / samp[samp.script == s].n_words.sum())
                 for s in ("arabic", "latin")]
    tok_cost = pd.DataFrame(rows).pivot(index="model", columns="script", values="tokens_per_word").round(2)
    display(tok_cost)

    return tok_cost

_MAXLEN = {}
def get_max_len(m, texts, key):
    if (m, key) not in _MAXLEN:
        lens = np.array([len(get_tok(m)(x, add_special_tokens=False)["input_ids"]) for x in texts])
        L = int(min(256, max(32, np.percentile(lens, 99))))
        _MAXLEN[(m, key)] = L
        print(f"max length for {m} on {key}: {L} tokens ({(lens > L).mean():.1%} of texts are cut)")
    return _MAXLEN[(m, key)]
