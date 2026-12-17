"""Result stores: one CSV row per run and test set, written after every run (run 1 notebook, 'Result store' cell).

Every run gets a key built from all its settings, so an interrupted session can resume and skip finished runs.
"""
import os, json
import pandas as pd
from . import config
from .state import S

FAILS = 0


class Store:
    def __init__(self, name):
        self.path = f"{config.OUT}/{name}"
        self.rows = pd.read_csv(self.path).to_dict("records") if os.path.exists(self.path) else []
        if config.RETRY_FAILED: self.rows = [r for r in self.rows if r.get("status", "ok") == "ok"]
    def has(self, key): return any(r["key"] == key and r.get("status", "ok") != "error" for r in self.rows)   # failed runs are tried again
    def add(self, rows):
        keys = {r["key"] for r in rows}
        self.rows = [r for r in self.rows if r["key"] not in keys] + rows      # a retried run replaces its old row
        pd.DataFrame(self.rows).to_csv(self.path, index=False)
        global FAILS
        bad = [r for r in rows if r.get("status") == "error"]
        FAILS = FAILS + 1 if bad else 0
        if FAILS >= 3:
            raise RuntimeError(f"Stopping: 3 runs in a row failed with an error. Last error: {bad[0].get('error')}")
    def df(self, ok_only=True):
        d = pd.DataFrame(self.rows)
        if len(d) and ok_only: d = d[d.status == "ok"].copy()
        return d


class JStore:                    # predictions and generated texts, keyed by run key
    def __init__(self, name):
        self.path = f"{config.OUT}/{name}"
        self.d = json.load(open(self.path)) if os.path.exists(self.path) else {}
    def put(self, k, v): self.d[k] = v; json.dump(self.d, open(self.path, "w"))


def open_stores(out=None):
    """Open (or create) the stores in the output folder and attach them to the shared state."""
    if out: config.set_out(out)
    os.makedirs(config.OUT, exist_ok=True)
    S.CLS, S.RNN, S.GEN = Store("cls_results.csv"), Store("rnn_results.csv"), Store("gen_results.csv")
    S.PREDS, S.GEN_OUT = JStore("cls_preds.json"), JStore("gen_outputs.json")
    return {n: len(s.rows) for n, s in (("LLM classification rows", S.CLS), ("RNN rows", S.RNN), ("generation rows", S.GEN))}
