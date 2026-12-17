"""Shared runtime state.

In the notebooks, the result stores and the prepared datasets were global variables shared by every cell.
Here they live on one object, `S`, which the data, model and experiment modules read and fill.
Nothing else about the code changes.
"""


class _State:
    # result stores (see store.py)
    CLS = RNN = GEN = PREDS = GEN_OUT = None
    # MYC (see datasets.prepare_myc)
    df = d = splits = splits_ne = test_texts_all = None
    # Atlasia (see datasets.prepare_atlasia)
    atl = atl_pool = atl_test = LABELS_ATL = None
    # Darija-SFT-Mixture (see generation.prepare_sft)
    gen_train = gen_test = gen_prompts = GEN_SCRIPTS = None


S = _State()
