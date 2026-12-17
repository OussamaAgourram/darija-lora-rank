"""Datasets: MYC (sentiment, two scripts), its emoji-removed copy, and Atlasia (26-topic, synthetic).

The code inside each function is the code of the executed run-1 notebook cells ("Data 1: MYC audit and splits",
"Emoji-removed copy", "Data 2: Atlasia"), wrapped in functions. Results are attached to the shared state `S`.
"""
import re
import numpy as np, pandas as pd
from . import config
from .config import *
from .state import S
from .text import AR, LA, EMOJI_RE, detect_script, normalize, strip_emoji, has_emoji, load_stop_words
try:
    from IPython.display import display
except ImportError:
    display = print


def prepare_myc(myc_dir=None, verbose=True):
    """Load MYC (DATA_CLEANED.csv), clean it, and build the balanced splits used by every MYC experiment.

    Sets S.df (whole corpus), S.d (cleaned Arabic- and Latin-script comments, shuffled), S.splits (emoji kept),
    S.splits_ne (emoji removed) and S.test_texts_all (every test comment, excluded from word2vec).
    """
    myc_dir = myc_dir or config.MYC_DIR
    df = pd.read_csv(f"{myc_dir}/DATA_CLEANED.csv", encoding="utf-16").rename(columns={"sentence": "text", "polarity": "label"})
    df["label"] = (df["label"] == 1).astype(int)                     # 1 = positive, 0 = negative
    df["script"] = df["text"].map(detect_script)
    df["n_words"] = df["text"].str.split().str.len().clip(lower=1)
    if verbose:
        audit = df.groupby("script").agg(comments=("text", "size"), positive_share=("label", "mean"), median_words=("n_words", "median"))
        audit["share_of_corpus"] = audit["comments"] / len(df)
        print(f"Rows: {len(df):,}")
        display(audit.round(3))
        conf = (df.groupby("text")["label"].nunique() > 1).sum()
        print(f"Exact duplicate texts: {df['text'].duplicated().sum()} | texts with conflicting labels: {conf}")
        bins = pd.cut(np.arange(len(df)), 10, labels=False)
        print("Latin-script share along the file (10 bins):", df.groupby(bins)["script"].apply(lambda s: round((s == 'latin').mean(), 2)).tolist())
        print("-> if this changes along the file, the file is ordered by script and must be shuffled before sampling.")
        print("\nLatin-script samples (some are French or English, not Darija):")
        for t in df[df.script == "latin"].sample(6, random_state=1).text: print("  ", t[:110])

    d = df[df.script.isin(["arabic", "latin"])].copy()
    conflict = d.groupby("text")["label"].nunique()
    d = d[~d.text.isin(conflict[conflict > 1].index)]                   # same text with different labels
    d = d.drop_duplicates("text")                                        # exact duplicates
    d = d.sample(frac=1, random_state=SEED).reset_index(drop=True)       # shuffle

    def make_splits(script):
        s = d[d.script == script]
        test = pd.concat([s[s.label == c].head(N_TEST_PER_CLASS) for c in (0, 1)])
        rest = s.drop(test.index)
        n_tr = min(N_TRAIN_PER_CLASS, min((rest.label == c).sum() for c in (0, 1)))   # stay balanced
        train = pd.concat([rest[rest.label == c].head(n_tr) for c in (0, 1)])
        return train.sample(frac=1, random_state=SEED), test.sample(frac=1, random_state=SEED)

    splits = {s: make_splits(s) for s in ("arabic", "latin")}
    if verbose:
        rows = [dict(script=s, train=len(tr), test=len(te), train_pos_share=tr.label.mean(), test_pos_share=te.label.mean())
                for s, (tr, te) in splits.items()]
        display(pd.DataFrame(rows).set_index("script").round(2))

    splits = {s: (tr.reset_index(drop=True), te.reset_index(drop=True)) for s, (tr, te) in splits.items()}   # row order = prediction order
    splits_ne = {}
    for s, (tr, te) in splits.items():
        tr2, te2 = tr.assign(text=tr.text.map(strip_emoji)), te.assign(text=te.text.map(strip_emoji))
        print(f"{s:7s} emoji-removed: {int((tr2.text == '').sum())} empty train and {int((te2.text == '').sum())} empty test comments dropped")
        splits_ne[s] = (tr2[tr2.text != ""].reset_index(drop=True), te2[te2.text != ""].reset_index(drop=True))
    test_texts_all = set(pd.concat([te for _, te in splits.values()]).text)
    S.df, S.d, S.splits, S.splits_ne, S.test_texts_all = df, d, splits, splits_ne, test_texts_all
    load_stop_words(myc_dir)
    return splits, splits_ne


def myc_checks():
    """Leakage check (near-duplicates of test comments in the training set) and emoji share by script and label."""
    d, splits = S.d, S.splits
    train_norm = set(splits["arabic"][0].text.map(normalize))
    for te in ("arabic", "latin"):
        test = splits[te][1]; hit = test.text.map(normalize).isin(train_norm)
        print(f"{te:7s} test comments with a near-duplicate in the training set: {hit.sum()} / {len(test)} ({hit.mean():.1%})")

    has_emoji = lambda t: bool(EMOJI_RE.search(t))
    emoji_share = d.assign(has=d.text.map(has_emoji)).groupby(["script", "label"])["has"].mean().unstack()
    emoji_share.columns = ["negative", "positive"]
    print("\nShare of comments containing an emoji:"); display(emoji_share.round(3))
    return emoji_share


def audit_emoji_free():
    """Run 2, Part 0: how much of the label the emoji-free text alone can decide (duplicates with conflicting labels)."""
    d, splits_ne, OUT = S.d, S.splits_ne, config.OUT
    s_ = d.assign(free=d.text.map(strip_emoji))
    empty = (s_.free == "").groupby(s_.script).mean()
    s_ = s_[s_.free != ""].assign(norm=lambda x: x.free.map(normalize))
    g_ = s_.groupby("norm").label.agg(["nunique", "size", "mean"])
    s_["conflict"] = s_.norm.map(g_["nunique"]) > 1
    s_["dup"] = s_.norm.map(g_["size"]) > 1
    maj = s_.norm.map(g_["mean"]); s_["best_possible"] = np.where(s_.label == 1, maj >= 0.5, maj < 0.5) | ~s_.conflict
    audit_ef = s_.groupby("script").agg(comments=("text", "size"), duplicate_text=("dup", "mean"), conflicting_label=("conflict", "mean"), best_text_only_accuracy_given_duplicates=("best_possible", "mean"))
    audit_ef.insert(1, "empty_without_emoji", empty)
    display(audit_ef.round(4)); audit_ef.round(4).to_csv(f"{OUT}/table_audit_emoji_free.csv")
    print("The largest groups of comments that share their emoji-free text but not their label:")
    big = s_[s_.conflict].groupby("norm").filter(lambda x: len(x) >= 3).groupby("norm")
    for t, grp in sorted(big, key=lambda x: -len(x[1]))[:10]:
        print(f"   {t[:50]!r}: {len(grp)} comments, {grp.label.mean():.0%} positive | e.g. " + " || ".join(grp.text.head(3).str[:35]))
    for te in ("arabic", "latin"):
        trn = set(splits_ne[te][0].text.map(normalize)); tst = splits_ne[te][1]
        hit = tst.text.map(normalize).isin(trn)
        print(f"{te:7s} emoji-free test comments with a near-duplicate in the emoji-free training set: {hit.sum()} / {len(tst)} ({hit.mean():.1%})")
    return audit_ef


def prepare_atlasia(parquet_path=None, verbose=True):
    """Atlasia Moroccan Darija domain classifier (synthetic, 26 topics): audit, clean, fixed test set, nested training sets.

    parquet_path: local copy of data/train-00000-of-00001.parquet; downloaded from the Hugging Face Hub when omitted.
    """
    if parquet_path is None:
        from huggingface_hub import hf_hub_download
        parquet_path = hf_hub_download("atlasia/moroccan_darija_domain_classifier_dataset", "data/train-00000-of-00001.parquet", repo_type="dataset")
    atl = pd.read_parquet(parquet_path)
    atl = atl.rename(columns={"label": "label_name"})
    atl["script"] = atl.text.map(detect_script)
    atl["n_words"] = atl.text.str.split().str.len()
    DARIJA_AR = set("ديال ديالي ديالك بزاف واش هاد هادي هادا دابا غادي شنو كيفاش علاش فين مزيان بغيت كنت كاين كاينة خاصني خاص ماشي والو شي حيت".split())
    MSA_AR = set("الذي التي الذين سوف لكن هذا هذه ذلك تلك ليس لماذا كيف أين جدا يجب".split())
    def marker(t):
        w = set(re.findall(r"[؀-ۿ]+", t)); return len(w & DARIJA_AR), len(w & MSA_AR)
    mk = np.array([marker(t) for t in atl.text])
    atl["darija_marker"], atl["msa_marker"] = mk[:, 0] > 0, mk[:, 1] > 0
    K_ATL = atl.label_name.nunique()
    print(f"rows {len(atl):,} | classes {K_ATL} | exact duplicate texts {atl.text.duplicated().sum():,} | "
          f"texts with conflicting labels {(atl.groupby('text').label_name.nunique() > 1).sum():,}")
    print("script share:", atl.script.value_counts(normalize=True).round(3).to_dict())
    print(f"median words {atl.n_words.median():.0f} | has a Darija marker word {atl.darija_marker.mean():.1%} | has an MSA marker word {atl.msa_marker.mean():.1%}")
    display(atl.label_name.value_counts().rename("rows").to_frame().T)
    bins = pd.cut(np.arange(len(atl)), 10, labels=False)
    print("label of the first row in each tenth of the file:", atl.groupby(bins).label_name.first().tolist(), "-> the file is sorted by label, so it is shuffled before sampling")

    # clean and split: shuffle, remove duplicates and conflicting texts, balanced test set, nested training sets
    a = atl[atl.script == "arabic"].copy()
    conf = a.groupby("text").label_name.nunique(); a = a[~a.text.isin(conf[conf > 1].index)].drop_duplicates("text")
    a["norm"] = a.text.map(normalize); a = a.drop_duplicates("norm")                      # near-duplicates too
    a = a.sample(frac=1, random_state=SEED).reset_index(drop=True)
    LABELS_ATL = sorted(a.label_name.unique()); lab2id = {l: i for i, l in enumerate(LABELS_ATL)}
    a["label"] = a.label_name.map(lab2id)
    atl_test = pd.concat([a[a.label == c].head(ATL_TEST_PER_CLASS) for c in range(len(LABELS_ATL))]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    atl_pool = a.drop(a.index[a.text.isin(atl_test.text)])
    def atl_train(n):            # nested: the 1000-example set contains the 500-example set, and so on
        per = n // len(LABELS_ATL)
        return pd.concat([atl_pool[atl_pool.label == c].head(per) for c in range(len(LABELS_ATL))]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(f"after cleaning {len(a):,} rows; test set {len(atl_test)} ({ATL_TEST_PER_CLASS} per class, chance macro-F1 about {1/len(LABELS_ATL):.2f});",
          "training sizes", {n: len(atl_train(n)) for n in ATL_SIZES})
    S.atl, S.atl_pool, S.atl_test, S.LABELS_ATL = atl, atl_pool, atl_test, LABELS_ATL
    return atl_test


def atl_train(n):            # nested: the 1000-example set contains the 500-example set, and so on
    atl_pool, LABELS_ATL = S.atl_pool, S.LABELS_ATL
    per = n // len(LABELS_ATL)
    return pd.concat([atl_pool[atl_pool.label == c].head(per) for c in range(len(LABELS_ATL))]).sample(frac=1, random_state=SEED).reset_index(drop=True)


def get_cls_data(task, train_script="arabic", emoji="kept", n_train=None):
    """returns (train frame, {test name: test frame}, number of classes)"""
    if task == "myc":
        sp = S.splits if emoji == "kept" else S.splits_ne
        return sp[train_script][0], {"arabic": sp["arabic"][1], "latin": sp["latin"][1]}, 2
    return atl_train(n_train), {"test": S.atl_test}, len(S.LABELS_ATL)
