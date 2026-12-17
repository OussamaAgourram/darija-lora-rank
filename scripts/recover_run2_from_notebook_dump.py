"""Rebuild run 2's result CSVs from the text dump its notebook printed in its last cells.

Run 2 (A100 80GB, emoji removed, generation) printed every result CSV in full before the runtime ended
("Everything in text form" cell). Review sheets are skipped: their comment text was cut to 120 characters in the dump.

    python scripts/recover_run2_from_notebook_dump.py notebooks/full_runs/run2_a100_emoji_removed_and_generation.ipynb results/all_runs
"""
import io, os, re, sys, json
import pandas as pd

NB, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
cells = json.load(open(NB))["cells"]
dump = next(c for c in cells if c["cell_type"] == "code" and "Everything in text form" not in "".join(c["source"])
            and "".join(c["source"]).startswith("for name in sorted(os.listdir(OUT)):"))
text = "".join("".join(o.get("text", "")) for o in dump["outputs"] if o.get("output_type") == "stream")
parts = re.split(r"\n===== (.+?) =====\n", "\n" + text)
for name, body in zip(parts[1::2], parts[2::2]):
    if name.startswith("review_sheet"): continue
    df = pd.read_csv(io.StringIO(body.strip("\n")))
    target = f"run2_{name}" if name.endswith("_results.csv") else name
    df.to_csv(f"{OUT}/{target}", index=False)
    print(f"{target:62s} {df.shape}")
