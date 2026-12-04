# HW2 measured results

See the [experiment setup](../../../HW2_report.md) for the controls and evaluation protocol.

## Tokenizers

| Run | Final bpb | Best bpb | Best step | Training-set passes |
|---|---:|---:|---:|---:|
| byte | 2.1096 | 2.1086 | 1750 | 16.32 |
| char | 2.1166 | 2.1072 | 1750 | 16.32 |
| sp_bpe_2048 | 2.3780 | 2.1110 | 500 | 43.42 |
| sp_bpe_512 | 2.1547 | 2.1134 | 1250 | 29.30 |
| word_8192 | 2.3007 | 2.0999 | 750 | 36.64 |
| word_8192_dropout_03 | 2.0757 | 2.0757 | 2000 | 36.64 |

The 8,192-entry word baseline's final-minus-best gap was 0.2008 bpb. With stronger dropout the gap was 0.0000 bpb, and final bpb changed by -0.2250. This comparison uses one seed.

Per-token loss depends on how much text each token represents. Bits per byte divides the total coding cost by the UTF-8 bytes scored, giving the tokenizer comparisons a common unit.

## FineWeb recipe

[Validation curves](../sweeps/hw2_recipe/curves.png) · [Final bpb by recipe](../sweeps/hw2_recipe/summary.md) · [Per-seed differences](recipe_paired_differences.csv)

- rmsnorm_rope versus textbook_gpt: -0.3690 bpb on average.
- wsd_adamw versus rmsnorm_rope: -0.0256 bpb on average.
- muon_wsd versus wsd_adamw: -0.2008 bpb on average.

rmsnorm_rope gave the largest measured gain, -0.3690 bpb.

All three tested changes improved the two-seed mean, matching the tutorial's direction.
The smaller model, shorter token budget, and different MLP and learning-rate settings limit direct comparisons with the tutorial's larger runs. Two seeds provide limited evidence.

## Scaling and compute allocation

![Validation bpb versus parameters and estimated FLOPs](scaling.png)

The bpb gains per doubling of non-embedding parameters were +0.0628, +0.0515, +0.0415 across successive size intervals. The final interval flattened relative to the previous interval.

The baseline reached 2.0483 bpb. The larger model reached 2.0082 bpb at 1.86× the baseline FLOPs. Doubling tokens reached 1.9161 bpb at 2.00× the baseline FLOPs. At this budget I would choose more tokens based on the measured bpb.
