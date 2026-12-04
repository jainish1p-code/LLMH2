# Homework 2: Tokenizers and pre-training on web text

This report follows the HW2 requirements in the `nanolm` tutorial. All experiments use
bits-per-byte (bpb), which is the tokenizer-independent metric for cross-tokenizer
comparisons. Raw run directories, resolved configs, logs, and generated figures are kept
under `outputs/nanolm/`.

## Reproducibility

Install the dependencies and prepare the FineWeb shard.

```bash
python -m pip install -r requirements.txt
python -m nanolm.prepare --golf-shards 1 --dest data/golf
python -m pytest nanolm/tests -q
```

Run the studies and generate the analysis artifacts.

```bash
bash run_hw2.sh python
```

The tokenizer sweep uses five variants from the tutorial on Tiny Shakespeare. All use
the same Transformer body and 16,384,000 training tokens. Vocabulary size changes
the embedding and output costs, and different tokenizers cover different amounts
of raw text per training token.

The FineWeb recipe study uses a 4-layer, width-256 GPT and 16,384,000 training tokens
per run. The two paired seeds are 1337 and 42. GELU is held fixed across the four
rows. The architecture comparison bundles RMSNorm, RoPE, and removal of biases.
The schedule comparison holds AdamW fixed. The optimizer comparison holds WSD
fixed and compares the full optimizer configurations, including Muon's matrix update.
Final FineWeb bpb uses the first 524,288 validation tokens, and the curves use a
fixed 131,072-token prefix.

The scaling study uses four sizes, seed 1337, and 16,384,000 tokens per size.
An additional 4-layer, width-256 model uses 32,768,000 tokens. Training is governed
by optimizer steps across all studies.

## Results

The runner generates [measured results](outputs/nanolm/hw2_report/results.md) once
all 19 jobs have finished. It also produces these artifacts.

- `outputs/nanolm/hw2_report/tokenizer_table.csv`
- `outputs/nanolm/hw2_report/scaling_table.csv`
- `outputs/nanolm/hw2_report/scaling.png`
- `outputs/nanolm/hw2_report/recipe_paired_differences.csv`
- `outputs/nanolm/hw2_report/model_vs_tokens.csv`
- `outputs/nanolm/sweeps/hw2_recipe/summary.md`
- `outputs/nanolm/sweeps/hw2_recipe/curves.png`

### Tokenizers

| tokenizer | final bpb | best bpb | best step | passes over train |
|---|---:|---:|---:|---:|
| pending run | — | — | — | — |

The tutorial identifies the 8,192-entry word tokenizer as prone to overfitting on
Tiny Shakespeare. The follow-up changes dropout from 0.1 to 0.3 and holds the
tokenizer, seed, token budget, and learning-rate schedule fixed. The validation
curve and the gap between best and final bpb will show whether this pattern appears
in the local baseline and whether stronger dropout reduces it.

### Training recipe

The successive paired differences are RMSNorm/RoPE minus textbook GPT, WSD with
AdamW minus cosine with AdamW, and Muon with WSD minus AdamW with WSD. Lower bpb
is better.

| recipe | mean final bpb | paired difference | paired p |
|---|---:|---:|---:|
| pending run | — | — | — |

### Scaling

At a fixed token budget, the scaling plot reports final and best bpb against both
non-embedding parameters and estimated training FLOPs. The discussion will state whether
the curve is still decreasing or visibly flattening over these four sizes.

## Discussion questions

Per-token loss cannot compare tokenizers because a token is not a fixed amount of text.
A word-piece or BPE token may cover several bytes, while a character token may cover one.
The losses therefore have different denominators and vocabularies. bpb converts total
negative log probability to bits and divides by the UTF-8 bytes in the same evaluation
text, making the comparison fair.

The most important recipe change will be identified from paired differences, not absolute
final scores alone. A published improvement that does not reproduce is not by itself a
contradiction: this budget is short, the corpus is small, and optimizer, learning-rate,
schedule, tokenizer, and seed interactions can change the ranking.

The 2× model versus 2× tokens comparison uses the width-256, 4-layer baseline,
the width-320, 5-layer model at the original token budget, and the baseline model
trained for twice as many tokens. Their measured bpb and estimated FLOPs will show
which allocation worked better at these sizes.
