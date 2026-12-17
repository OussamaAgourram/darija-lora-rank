# Prompts

Only the generation experiment (exp10) uses a prompt. The classification experiments (exp02–exp09) put a 2-way
(or 26-way for Atlasia) classification head on the model and feed the raw comment, with no prompt.

| File | Used by | Notes |
|---|---|---|
| `exp10_instruction_template.txt` | exp10_generation | `{prompt}` is the first user turn of a Darija-SFT-Mixture conversation and `{answer}` the first assistant turn. During training the loss is computed on the answer tokens and the end-of-sequence token only (prompt tokens get the label −100). At evaluation the model receives the template up to `### Response:` and generates up to 64 new tokens greedily (repetition penalty 1.1); text after a new `### Instruction` is cut. |

The template is defined in `src/darija/generation.py` (`fmt`) exactly as it ran in `notebooks/full_runs/run2_a100_emoji_removed_and_generation.ipynb`.
