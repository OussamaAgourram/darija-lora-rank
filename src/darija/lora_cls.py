"""LoRA / QLoRA sequence classification (run 2 cell "LoRA / QLoRA classification code"; run 1 is the same without
the `epochs` argument).

LoRA on all linear layers, alpha = 2 x rank, LoRA dropout 0.05; QLoRA stores the frozen weights in 4-bit NF4 with double
quantisation (compute in fp16). AdamW, learning rate 2e-4, linear schedule with 6% warm-up, gradient clipping 1.0,
fp16 mixed precision; larger batches use gradient accumulation over micro-batches.
"""
import gc, math, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, f1_score
from .config import *
from .state import S
from .datasets import get_cls_data
from .tokenization import get_tok, get_max_len

from transformers import AutoModelForSequenceClassification, AutoModelForCausalLM, BitsAndBytesConfig, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def load_base(m, quantize, grad_ckpt, causal=False, n_labels=2):
    Auto = AutoModelForCausalLM if causal else AutoModelForSequenceClassification
    kw = {} if causal else dict(num_labels=n_labels)
    if quantize:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        model = Auto.from_pretrained(MODELS[m]["hf"], quantization_config=bnb, device_map={"": 0}, **kw)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)
    else:
        model = Auto.from_pretrained(MODELS[m]["hf"], dtype=LOAD_DTYPE, **kw).to(DEVICE)
        if grad_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    model.config.pad_token_id = get_tok(m).pad_token_id
    if grad_ckpt: model.config.use_cache = False
    return model

def add_lora(model, rank, causal=False):
    cfg = LoraConfig(task_type="CAUSAL_LM" if causal else "SEQ_CLS", r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules="all-linear")
    model = get_peft_model(model, cfg)
    for p in model.parameters():                     # trainable weights in fp32 keep fp16 training stable
        if p.requires_grad: p.data = p.data.float()
    return model

def free():
    gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache()

def encode(m, frame, max_len):
    enc = get_tok(m)(list(frame.text), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return {k: v.to(DEVICE) for k, v in enc.items()}, torch.tensor(frame.label.values).to(DEVICE)

def train_cls(model, m, frame, batch, max_len, epochs=None):
    epochs = epochs or EPOCHS
    micro = min(batch, MODELS[m]["micro"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    total = epochs * math.ceil(len(frame) / batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_FP16)
    model.train(); ep_losses = []
    for ep in range(epochs):
        perm = np.random.permutation(len(frame)); losses = []
        for i in range(0, len(frame), batch):
            big = frame.iloc[perm[i:i + batch]]; step_loss = 0.0
            for j in range(0, len(big), micro):
                mb = big.iloc[j:j + micro]; enc, y = encode(m, mb, max_len)
                with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=USE_FP16):
                    loss = model(**enc, labels=y).loss
                if not torch.isfinite(loss): raise FloatingPointError("loss is not finite")
                wgt = len(mb) / len(big); scaler.scale(loss * wgt).backward(); step_loss += loss.item() * wgt
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); losses.append(step_loss)
        ep_losses.append(float(np.mean(losses)))
    return ep_losses

@torch.no_grad()
def predict_cls(model, m, frame, max_len):
    model.eval(); preds = []
    for i in range(0, len(frame), 32):
        enc, _ = encode(m, frame.iloc[i:i + 32], max_len)
        with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=USE_FP16):
            preds += model(**enc).logits.argmax(-1).tolist()
    return preds

def cls_key(task, m, method, rank, seed, train_script, batch, grad_ckpt, emoji, n_train):
    return f"{task}|{m}|{method}|r{rank}|s{seed}|{train_script}|b{batch}|gc{int(bool(grad_ckpt))}|{emoji}|n{n_train}"

def run_cls(rank, quantize=False, seed=SEED, m=MAIN, task="myc", train_script="arabic", batch=BATCH, grad_ckpt=None, emoji="kept", n_train=None, epochs=None):
    method = "QLoRA" if quantize else "LoRA"
    if grad_ckpt is None: grad_ckpt = quantize
    if quantize and DEVICE != "cuda": return
    key = cls_key(task, m, method, rank, seed, train_script, batch, grad_ckpt, emoji, n_train)
    if epochs and epochs != EPOCHS: key += f"|e{epochs}"
    if S.CLS.has(key): return
    tr, tests, n_cls = get_cls_data(task, train_script, emoji, n_train)
    max_len = get_max_len(m, pd.concat([tr.text] + [t.text for t in tests.values()]).tolist(), f"{task}-{emoji}")
    seed_all(seed); gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model, status, err, nan = None, "ok", "", float("nan")
    losses, tt, peak, n_tr, res, preds = [nan], nan, nan, nan, {}, {}
    try:
        model = add_lora(load_base(m, quantize, grad_ckpt, n_labels=n_cls), rank)
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if DEVICE == "cuda": torch.cuda.synchronize()
        t0 = time.time(); losses = train_cls(model, m, tr, batch, max_len, epochs)
        if DEVICE == "cuda": torch.cuda.synchronize()
        tt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else nan
        for name, te in tests.items():
            p = predict_cls(model, m, te, max_len); preds[name] = p
            res[name] = (accuracy_score(te.label, p), f1_score(te.label, p, average="macro"))
    except torch.cuda.OutOfMemoryError: status = "oom"
    except FloatingPointError: status = "nan"
    except Exception as e: status, err = "error", f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        model = None; free()
    rows = [dict(key=key, epochs=epochs or EPOCHS, status=status, error=err, task=task, model=m, method=method, rank=rank, seed=seed, train_script=train_script,
                 test_set=name, batch=batch, grad_ckpt=bool(grad_ckpt), emoji=emoji, n_train=len(tr), max_len=max_len,
                 acc=round(res.get(name, (nan, nan))[0], 4), macro_f1=round(res.get(name, (nan, nan))[1], 4),
                 loss_ep1=round(losses[0], 4), loss_last=round(losses[-1], 4), train_time_s=round(tt, 1), peak_gpu_gb=round(peak, 2),
                 trainable_params=n_tr) for name in tests]
    S.CLS.add(rows)
    head = f"{task:7s} {m:12s} {method:5s} r={rank:<2d} s={seed:<2d} b={batch:<2d} gc={int(grad_ckpt)} {emoji:7s} {train_script:6s} n={len(tr):4d}"
    if epochs and epochs != EPOCHS: head += f" e={epochs}"
    if status == "ok":
        S.PREDS.put(key, preds)
        print(head + f" | loss {losses[0]:.3f} -> {losses[-1]:.3f} | " + " | ".join(f"{k} F1 {v[1]:.3f}" for k, v in res.items()) + f" | {tt:4.0f}s | {peak:5.2f} GB")
    else:
        print(head + f" | FAILED: {status} {err}")

def cls_df():
    c = S.CLS.df()
    if len(c): c["grad_ckpt"] = c.grad_ckpt.astype(bool)
    return c
def default_gc(c): return c.grad_ckpt == (c.method == "QLoRA")
def main_grid(c=None, m=MAIN):
    """MYC, Arabic-trained, emoji kept, batch 16, each method's default checkpointing"""
    c = cls_df() if c is None else c
    if len(c) == 0: return c
    return c[(c.task == "myc") & (c.model == m) & (c.batch == BATCH) & (c.emoji == "kept") & (c.train_script == "arabic") & default_gc(c)]
