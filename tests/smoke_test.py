"""CPU smoke test of the whole pipeline with tiny, randomly initialised models.

It checks that the code runs end to end (data, RNN baselines, LoRA classification with both model families, statistics,
generation) without a GPU or access to the Hugging Face Hub. The scores it prints are meaningless: the models are random
and tiny. The reported results come only from the A100 runs (notebooks/full_runs, results/).

    python tests/smoke_test.py --myc data/raw/MYC

Builds a byte-level BPE tokenizer on MYC text, a 2-layer Qwen2 and a 2-layer GPT-2 with that tokenizer, and a small
synthetic table in the Darija-SFT-Mixture format (MYC comments as answers) to exercise the generation code.
"""
import os, sys, argparse, tempfile, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def build_tiny_models(model_dir, texts):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, GPT2Config, GPT2LMHeadModel
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=1500, special_tokens=["<|endoftext|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    eos = fast.eos_token_id
    for name, model in (("qwen-tiny", Qwen2ForCausalLM(Qwen2Config(vocab_size=len(fast), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                                                                   eos_token_id=eos, bos_token_id=eos, pad_token_id=eos, tie_word_embeddings=True))),
                        ("gpt2-tiny", GPT2LMHeadModel(GPT2Config(vocab_size=len(fast), n_embd=64, n_layer=2, n_head=4, n_positions=512,
                                                                 eos_token_id=eos, bos_token_id=eos)))):
        model.save_pretrained(f"{model_dir}/{name}"); fast.save_pretrained(f"{model_dir}/{name}")


def synthetic_sft(path, d):
    """A small table with the columns of Darija-SFT-Mixture (dataset, id, messages, direction)."""
    import pandas as pd
    rows = []
    for i, t in enumerate(d.text.head(6000)):
        rows.append(dict(dataset="doda" if i % 3 else "sharegpt", id=str(i), direction="ar_dr" if i % 2 else None,
                         messages=[{"role": "user", "content": f"ترجم هادشي: {t[:40]}"}, {"role": "assistant", "content": t}]))
    pd.DataFrame(rows).to_parquet(path)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--myc", default=os.path.join(ROOT, "data/raw/MYC")); a = p.parse_args()
    work = tempfile.mkdtemp(prefix="darija_smoke_")
    os.environ["DARIJA_MODEL_DIR"] = f"{work}/models"; os.environ["DARIJA_OUT"] = f"{work}/out"
    import pandas as pd, torch
    torch.set_num_threads(2)
    raw = pd.read_csv(f"{a.myc}/DATA_CLEANED.csv", encoding="utf-16").sentence.astype(str).tolist()
    build_tiny_models(f"{work}/models", raw)

    from darija import config
    from darija.store import open_stores
    from darija.state import S
    from darija.datasets import prepare_myc
    from darija.rnn import run_rnn
    from darija.lora_cls import run_cls
    from darija.generation import prepare_sft, run_gen
    from darija import stats
    assert config.DEVICE == "cpu", "the smoke test is meant for CPU"
    print(open_stores(f"{work}/out"))
    prepare_myc(a.myc, verbose=False)
    config.MODELS["Qwen2.5-1.5B"]["micro"] = 16
    run_rnn("MYC-LSTM", "myc", "arabic", "removed", 42)
    for m in ("Qwen2.5-1.5B", "GPT-2 XL"):
        run_cls(4, False, 42, m=m, emoji="removed")
        run_cls(8, False, 42, m=m, emoji="removed", batch=64)
    run_cls(4, False, 1, emoji="removed", epochs=1)                 # the run-2 `epochs` argument
    run_cls(8, True, 42)                                            # QLoRA: skipped on CPU by design
    c = stats.merge_runs(S.CLS.df().iloc[:0], S.CLS.df())
    print("hypothesis rows:", len(stats.hypothesis_table(c, S.RNN.df())))
    synthetic_sft(f"{work}/sft.parquet", S.d)
    prepare_sft(f"{work}/sft.parquet")
    run_gen(0); run_gen(4, 42)
    print("h4 rows:", len(stats.h4_table(c, S.GEN.df())))
    for name in ("cls_results.csv", "rnn_results.csv", "gen_results.csv"):
        df = pd.read_csv(f"{work}/out/{name}")
        assert (df.status == "ok").all(), df[df.status != "ok"][["key", "status", "error"]]
        print(f"{name}: {df.key.nunique()} runs, all ok")
    print("SMOKE TEST PASSED (scores are meaningless: tiny random models)")


if __name__ == "__main__":
    main()
