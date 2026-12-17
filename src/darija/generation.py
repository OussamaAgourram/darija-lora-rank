"""Stage 3, generation: instruction-tuning Qwen2.5-1.5B on Darija-SFT-Mixture (run 2 cells "Part 4").

Data: first file of Darija-SFT-Mixture, first user/assistant turn; sentiment sources removed (they contain MYC) and answers
in English, French or MSA removed; answers labelled by script; Latin-script answers kept only when a translation direction
is given or the text looks like Darija. Training: LoRA on all linear layers, loss on the answer tokens only, 1 epoch,
batch 16 (micro-batch 4), AdamW 2e-4. Evaluation: per-token negative log-likelihood of held-out answers (perplexity =
exp(nll)), chrF of greedy generations (64 new tokens, repetition penalty 1.1) and the share of answers in the expected script.
"""
import gc, math, re, time
import numpy as np, pandas as pd, torch
import sacrebleu
from transformers import get_linear_schedule_with_warmup
from .config import *
from .state import S
from .text import detect_script, lang_hint
from .tokenization import get_tok
from .lora_cls import load_base, add_lora, free
try:
    from IPython.display import display
except ImportError:
    display = print


def prepare_sft(parquet_path=None):
    """Load and filter Darija-SFT-Mixture, then build the training set (4,000), the test set and the generation prompts.

    parquet_path: local copy of data/train-00000-of-00002.parquet; downloaded from the Hugging Face Hub when omitted.
    """
    if parquet_path is None:
        from huggingface_hub import hf_hub_download
        parquet_path = hf_hub_download("MBZUAI-Paris/Darija-SFT-Mixture", "data/train-00000-of-00002.parquet", repo_type="dataset")
    sft = pd.read_parquet(parquet_path, columns=["dataset", "id", "messages", "direction"])
    def first_turn(msgs):
        u = next((x["content"] for x in msgs if x["role"] == "user"), None); a_ = next((x["content"] for x in msgs if x["role"] == "assistant"), None)
        return u, a_
    sft[["prompt", "answer"]] = pd.DataFrame([first_turn(list(m_)) for m_ in sft.messages], index=sft.index)
    sft = sft.dropna(subset=["prompt", "answer"])
    print("rows per source (first file):"); display(sft.dataset.value_counts().head(25).to_frame().T)
    print("translation directions:", sft.direction.value_counts().to_dict())

    SENTI = re.compile(r"senti|msda|msac|elec|myc|^mac(_|$)|hardcoded", re.I)
    TO_OTHER_LANGUAGE = re.compile(r"_(en|fr|msa)$", re.I)            # output in English, French or MSA: not Darija
    sft = sft[~sft.dataset.astype(str).str.contains(SENTI)]
    sft = sft[~sft.direction.astype(str).str.contains(TO_OTHER_LANGUAGE)].copy()
    sft["script"] = sft.answer.map(detect_script)
    print("answers by direction and script (before the Latin check):")
    display(pd.crosstab(sft.direction.fillna("(none)"), sft.script))
    has_dir = sft.direction.notna()
    latin_ok = (sft.script == "latin") & (has_dir | (sft.answer.map(lang_hint) == "darija?"))
    sft = sft[(sft.script == "arabic") | latin_ok]
    gt = get_tok(MAIN)
    sft = sft[(sft.prompt.str.len() + sft.answer.str.len()) < GEN_MAX_LEN * 3]          # cheap pre-filter before tokenizing
    sft["n_tok"] = [len(gt(p + a_, add_special_tokens=False)["input_ids"]) for p, a_ in zip(sft.prompt, sft.answer)]
    sft = sft[sft.n_tok <= GEN_MAX_LEN - 20].drop_duplicates("prompt").sample(frac=1, random_state=SEED).reset_index(drop=True)
    print("usable rows by answer script:", sft.script.value_counts().to_dict())
    if (sft.script == "latin").sum() < 500: print(">>> WARNING: fewer than 500 Latin-script answers; check the table above <<<")
    n_lat_test = min(300, int((sft.script == "latin").sum() * 0.3)); n_ar_test = 300
    gen_test = pd.concat([sft[sft.script == "arabic"].head(n_ar_test), sft[sft.script == "latin"].head(n_lat_test)])
    rest = sft.drop(gen_test.index)
    n_lat_tr = min(GEN_N_TRAIN // 2, int((rest.script == "latin").sum()))
    gen_train = pd.concat([rest[rest.script == "latin"].head(n_lat_tr), rest[rest.script == "arabic"].head(GEN_N_TRAIN - n_lat_tr)]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    GEN_SCRIPTS = [s for s in ("arabic", "latin") if (gen_test.script == s).sum() >= 50]
    gen_prompts = pd.concat([gen_test[gen_test.script == s].head(50) for s in GEN_SCRIPTS]).reset_index(drop=True)
    print(f"train {len(gen_train)} ({(gen_train.script == 'latin').mean():.0%} Latin) | test {len(gen_test)} | generation prompts {len(gen_prompts)} | scripts evaluated {GEN_SCRIPTS}")
    print("by source in training:", gen_train.dataset.value_counts().head(10).to_dict())
    for _, x in gen_train[gen_train.script == "latin"].head(5).iterrows(): print("  LATIN EXAMPLE:", x.prompt[:80].replace("\n", " "), "->", x.answer[:80].replace("\n", " "))
    S.gen_train, S.gen_test, S.gen_prompts, S.GEN_SCRIPTS = gen_train, gen_test, gen_prompts, GEN_SCRIPTS
    return gen_train, gen_test, gen_prompts


def fmt(p): return f"### Instruction:\n{p.strip()}\n\n### Response:\n"
def gen_batch(m, frame):
    t = get_tok(m); ids, labs = [], []
    for p, a_ in zip(frame.prompt, frame.answer):
        pi = t(fmt(p), add_special_tokens=False)["input_ids"]; ai = t(a_.strip(), add_special_tokens=False)["input_ids"] + [t.eos_token_id]
        x = (pi + ai)[:GEN_MAX_LEN]; y = ([-100] * len(pi) + ai)[:GEN_MAX_LEN]; ids.append(x); labs.append(y)
    L = max(map(len, ids))
    X = torch.full((len(ids), L), t.pad_token_id); Y = torch.full((len(ids), L), -100); A = torch.zeros((len(ids), L), dtype=torch.long)
    for k, (x, y) in enumerate(zip(ids, labs)): X[k, :len(x)] = torch.tensor(x); Y[k, :len(y)] = torch.tensor(y); A[k, :len(x)] = 1
    return X.to(DEVICE), A.to(DEVICE), Y.to(DEVICE)

@torch.no_grad()
def answer_nll(model, m, frame, micro=4):
    model.eval(); tot, n = 0.0, 0
    for i in range(0, len(frame), micro):
        X, A, Y = gen_batch(m, frame.iloc[i:i + micro])
        with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=USE_FP16):
            logits = model(input_ids=X, attention_mask=A).logits
        lp = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), Y[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
        tot += lp.item(); n += (Y[:, 1:] != -100).sum().item()
    return tot / max(n, 1)

@torch.no_grad()
def generate(model, m, prompts, bs=8):
    t = get_tok(m); t.padding_side = "left"; outs = []
    model.eval(); model.config.use_cache = True
    try:
        for i in range(0, len(prompts), bs):
            enc = t([fmt(p) for p in prompts[i:i + bs]], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
            with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=USE_FP16):
                g_ = model.generate(**enc, max_new_tokens=GEN_NEW_TOKENS, do_sample=False, repetition_penalty=1.1, pad_token_id=t.pad_token_id, eos_token_id=t.eos_token_id)
            outs += [x.split("### Instruction")[0].strip() for x in t.batch_decode(g_[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    finally:
        t.padding_side = "right"
    return outs

def run_gen(rank, seed=SEED, m=MAIN, micro=4, batch=16):
    gen_train, gen_test, gen_prompts, GEN_SCRIPTS = S.gen_train, S.gen_test, S.gen_prompts, S.GEN_SCRIPTS
    key = f"gen|{m}|r{rank}|s{seed}|n{len(gen_train)}"
    if S.GEN.has(key) or (rank == 0 and seed != SEED): return
    seed_all(seed); gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model, status, err, tt, losses, nan = None, "ok", "", 0.0, [], float("nan")
    res = {}
    try:
        model = load_base(m, False, True, causal=True)
        if rank > 0:
            model = add_lora(model, rank, causal=True); params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=LR); steps = math.ceil(len(gen_train) / batch)
            sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps); scaler = torch.amp.GradScaler("cuda", enabled=USE_FP16)
            model.train(); t0 = time.time(); perm = np.random.permutation(len(gen_train))
            for i in range(0, len(perm), batch):
                big = gen_train.iloc[perm[i:i + batch]]; sl = 0.0
                for j in range(0, len(big), micro):
                    X, A, Y = gen_batch(m, big.iloc[j:j + micro])
                    with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=USE_FP16):
                        loss = model(input_ids=X, attention_mask=A, labels=Y).loss
                    if not torch.isfinite(loss): raise FloatingPointError
                    scaler.scale(loss * len(X) / len(big)).backward(); sl += loss.item() * len(X) / len(big)
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); losses.append(sl)
            tt = time.time() - t0
        for s in GEN_SCRIPTS: res[f"nll_{s}"] = answer_nll(model, m, gen_test[gen_test.script == s])
        outs = generate(model, m, list(gen_prompts.prompt))
        for s in GEN_SCRIPTS:
            idx = gen_prompts.index[gen_prompts.script == s]; hyp = [outs[i] for i in idx]; ref = list(gen_prompts.answer[idx])
            res[f"chrf_{s}"] = sacrebleu.corpus_chrf(hyp, [ref]).score
            res[f"script_match_{s}"] = float(np.mean([detect_script(h) == s for h in hyp]))
        S.GEN_OUT.put(key, outs)
    except torch.cuda.OutOfMemoryError: status = "oom"
    except Exception as e: status, err = "error", f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        peak = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else nan
        model = None; free()
    row = dict(key=key, status=status, error=err, model=m, rank=rank, seed=seed, n_train=len(gen_train), train_time_s=round(tt, 1), peak_gpu_gb=round(peak, 2),
               train_loss_first=round(np.mean(losses[:10]), 4) if losses else nan, train_loss_last=round(np.mean(losses[-10:]), 4) if losses else nan, **{k: round(v, 4) for k, v in res.items()})
    S.GEN.add([row])
    print(f"gen {m} r={rank:<2d} s={seed:<2d} | " + (" | ".join(f"{k} {v:.3f}" for k, v in res.items()) if status == "ok" else f"FAILED {status} {err}") + f" | {tt:4.0f}s")
