"""How Much Rank Is Enough? LoRA and QLoRA for Moroccan Darija: the experiment code.

Modules (in pipeline order):
    config        settings shared by every experiment (seeds, ranks, learning rate, models)
    state         shared runtime state (result stores, prepared datasets)
    store         result stores: one CSV row per run and test set, resumable
    text          script detection, emoji removal, normalisation, MYC-LSTM tokenizer
    datasets      MYC splits (emoji kept / removed), audits, Atlasia learning-curve sets
    tokenization  tokenizers, tokens-per-word cost, maximum input length
    rnn           MYC-LSTM and char-BiLSTM baselines
    lora_cls      LoRA / QLoRA sequence classification
    generation    instruction tuning and generation metrics (perplexity, chrF, script match)
    experiments   the experiment grids exp02-exp10, as run on the A100
    stats         confidence intervals, rank slopes, ANOVA, eta squared, hypothesis tables
    run           command line entry point
"""
