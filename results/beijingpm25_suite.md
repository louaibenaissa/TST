# BeijingPM2.5: experiment suite (2026-12-05)

Test RMSE of every run, seeds 0, 1, 2, with the scripts and `configs/beijingpm25/`. The per-epoch histories were not kept.

- `paper_*`: the paper's protocol. Train on the whole training set; the test set is evaluated after every epoch.
- Other configs: train on 80% of the training set and pick the epoch on the other 20% (`test at best val.` does not use the test set). d = 128, cosine decay over 30 epochs; fine-tuning starts from `cosine_pretrain`.

## Findings

- **The supervised result reproduces; the pre-trained one does not.** Pre-training helps on every seed and under both protocols, but by 2 to 4 RMSE, not the paper's 6.9.
- **Choosing the best epoch on the test set gains 6 to 7 RMSE** with a constant learning rate (`paper_finetune`: 56.76 at the best epoch, 63.04 at the last one).
- **Cosine decay gives a good final model.** `ft_cosine` scores 59.52 without looking at the test set, with 80% of the data and 30 epochs. In pre-training, 200 cosine epochs reach a lower loss than 700 constant ones (0.434 vs 0.467).
- **Pre-training validation is mostly mask noise.** One checkpoint scores 0.39 to 0.54 over 10 mask draws, so the paper protocol's best pre-training epoch is a lucky draw. Fixed validation masks remove this noise.
- **Dropout and weight decay do not help**, and AdamW does the same as RAdam.
- **The train/test split is by time.** Train covers March 2013 to December 2015, test January 2016 to February 2017, with each day appearing for about 12 stations. A random validation split shares days with training, so validation (about 41) is much easier than test (about 60): the gap is a shift between years, not overfitting. Validation also ranks the settings poorly: `ft_enclr` is 4th of 6 fine-tuned settings on validation, but 1st on test.
- **Data.** The files are byte-identical to the 2020 archive the paper used: 11,918 training and 5,048 test samples. The paper's 12,432 / 5,100 add up to the 17,532 series quoted in the file header, not to the samples in the files. The official code scores 60.57 (best test epoch) and 65.06 (final) on the supervised protocol with seed 42, the same behaviour as ours.

## Mean ± std over the 3 seeds

| config | change | test at best val. epoch | best val. | final epoch | mean of last 5 epochs | best test epoch |
|---|---|---|---|---|---|---|
| `paper_supervised` | paper, supervised only | - | - | 66.91 ± 2.58 | 66.90 ± 1.53 | 59.53 ± 1.36 |
| `paper_finetune` | paper, pre-trained | - | - | 63.04 ± 0.59 | 64.16 ± 0.34 | 56.76 ± 1.59 |
| `sup_cosine` | supervised only | 61.86 ± 1.40 | 45.28 ± 0.78 | 62.08 ± 1.23 | 62.08 ± 1.48 | 59.34 ± 1.22 |
| `sup_reg` | + dropout 0.3, weight decay 0.1 | 70.66 ± 3.49 | 58.38 ± 3.35 | 73.18 ± 0.77 | 73.18 ± 1.75 | 68.95 ± 3.94 |
| `ft_cosine` | pre-trained | 59.52 ± 0.95 | 41.36 ± 0.39 | 59.68 ± 0.76 | 59.76 ± 0.85 | 57.86 ± 0.67 |
| `ft_wd` | + weight decay 0.1 | 59.91 ± 0.67 | 41.37 ± 0.25 | 59.86 ± 0.73 | 59.92 ± 0.45 | 57.83 ± 0.89 |
| `ft_dropout` | + dropout 0.3 | 60.18 ± 0.17 | 45.80 ± 0.59 | 60.77 ± 0.68 | 60.74 ± 0.38 | 59.13 ± 0.22 |
| `ft_enclr` | encoder lr 1e-4, head 1e-3 | 58.75 ± 1.89 | 47.18 ± 0.87 | 58.81 ± 2.10 | 58.84 ± 1.86 | 58.42 ± 1.79 |
| `ft_all` | the three changes above | 62.74 ± 1.08 | 51.39 ± 0.60 | 63.24 ± 1.53 | 63.22 ± 1.10 | 62.74 ± 1.08 |
| `ft_all_adamw` | `ft_all` with AdamW | 62.72 ± 1.62 | 49.72 ± 1.00 | 63.08 ± 1.77 | 62.98 ± 1.54 | 62.13 ± 1.08 |

Pre-training (RMSE on hidden values, standardized units):

| config | train, last 10 epochs | best val. | final val. | epoch kept |
|---|---|---|---|---|
| `paper_pretrain` (700 epochs, constant lr, new masks each epoch) | 0.4667 ± 0.0083 | 0.3657 ± 0.0044 | 0.4667 ± 0.0202 | 554 ± 107 |
| `cosine_pretrain` (200 epochs, cosine, fixed val. masks) | 0.4341 ± 0.0078 | 0.4323 ± 0.0415 | 0.4362 ± 0.0411 | 165 ± 25 |

Reference: paper Table 1, 60.357 supervised and 53.492 pre-trained (best test epoch); official code, supervised, seed 42: 60.57 best test epoch, 65.06 final.

## Per seed

Test RMSE; the epoch is in brackets.

| config | seed | test at best val. epoch | final epoch | best test epoch |
|---|---|---|---|---|
| `paper_supervised` | 0 | - | 69.53 | 60.02 (21) |
| | 1 | - | 66.81 | 57.99 (19) |
| | 2 | - | 64.38 | 60.57 (38) |
| `paper_finetune` | 0 | - | 62.79 | 58.12 (18) |
| | 1 | - | 63.72 | 57.15 (7) |
| | 2 | - | 62.62 | 55.01 (10) |
| `sup_cosine` | 0 | 60.85 (26) | 61.09 | 57.96 (14) |
| | 1 | 61.26 (27) | 61.68 | 59.79 (10) |
| | 2 | 63.46 (29) | 63.46 | 60.27 (12) |
| `sup_reg` | 0 | 66.98 (8) | 73.26 | 66.98 (8) |
| | 1 | 71.09 (20) | 72.36 | 66.38 (9) |
| | 2 | 73.91 (29) | 73.91 | 73.48 (9) |
| `ft_cosine` | 0 | 59.34 (29) | 59.34 | 58.26 (23) |
| | 1 | 60.55 (29) | 60.55 | 58.24 (9) |
| | 2 | 58.67 (27) | 59.15 | 57.09 (16) |
| `ft_wd` | 0 | 60.65 (29) | 60.65 | 58.28 (12) |
| | 1 | 59.72 (29) | 59.72 | 58.39 (18) |
| | 2 | 59.35 (27) | 59.20 | 56.81 (9) |
| `ft_dropout` | 0 | 60.24 (25) | 61.53 | 59.23 (16) |
| | 1 | 60.31 (28) | 60.52 | 58.88 (18) |
| | 2 | 59.99 (27) | 60.24 | 59.29 (19) |
| `ft_enclr` | 0 | 59.70 (26) | 59.82 | 59.12 (24) |
| | 1 | 59.97 (27) | 60.21 | 59.76 (28) |
| | 2 | 56.57 (27) | 56.40 | 56.38 (20) |
| `ft_all` | 0 | 63.92 (26) | 64.86 | 63.92 (26) |
| | 1 | 62.47 (28) | 63.04 | 62.47 (28) |
| | 2 | 61.82 (29) | 61.82 | 61.82 (29) |
| `ft_all_adamw` | 0 | 61.78 (24) | 63.15 | 61.78 (24) |
| | 1 | 64.59 (27) | 64.81 | 63.34 (9) |
| | 2 | 61.80 (28) | 61.27 | 61.27 (20) |
