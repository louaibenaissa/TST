# TST: a Transformer for multivariate time series

MVA course project. We re-implement from scratch the Time Series Transformer (TST) of Zerveas et al., *A Transformer-based Framework for Multivariate Time Series Representation Learning*, KDD 2021 ([arXiv:2010.02803](https://arxiv.org/abs/2010.02803), [official code](https://github.com/gzerveas/mvts_transformer)). We reproduce its regression results, then test improvements.

## Repository

| path | content |
|---|---|
| `notebooks/TST_reproduction.ipynb` | The paper's protocol, end to end: data, model, masked pre-training, training, comparison with the paper. |
| `train.py`, `pretrain.py`, `src/` | The same model as scripts: supervised training or fine-tuning, and masked pre-training. |
| `configs/<dataset>/*.yaml` | One file per experiment; `paper_*` follow the paper's protocol. |
| `results/beijingpm25_suite.md` | Results of our experiments on BeijingPM2.5. |

```
uv sync
uv run python train.py configs/beijingpm25/paper_supervised.yaml --seed 0
uv run python pretrain.py configs/beijingpm25/paper_pretrain.yaml --seed 0
uv run python train.py configs/beijingpm25/paper_finetune.yaml --seed 0
```

The data is downloaded on first use into `data/`, and outputs go to `runs/`.

## Done

**Implementation.** Model, masking, loss and training match the official code. `aeon` 1.6.0 drops the minus signs of timestamped `.ts` files, so we parse the files ourselves.

**Reproduction of Table 1** with the paper's protocol (test RMSE at the best test epoch, mean over 3 seeds):

| | paper, supervised | ours, supervised | paper, pre-trained | ours, pre-trained |
|---|---|---|---|---|
| AppliancesEnergy | 2.228 | 2.62 | 2.375 | 2.70 |
| BeijingPM2.5 | 60.357 | 59.53 | 53.492 | 56.76 |

The supervised result reproduces on BeijingPM2.5. Pre-training helps there, but by about 3 RMSE instead of 7. On AppliancesEnergy, which has only 95 training samples, pre-training does not help, as in the paper.

**Experiments on BeijingPM2.5**, in [`results/beijingpm25_suite.md`](results/beijingpm25_suite.md):
- choosing the epoch on a validation split instead of the test set;
- cosine learning-rate decay;
- dropout, weight decay, AdamW, and a lower learning rate for the encoder.

The best fine-tuned setting reaches 59.5 without looking at the test set.

## Next

- **Classification**: the paper's UEA classification datasets, which need a classification head and a cross-entropy loss.
- **Recent improvements**:
  - RevIN (per-sample normalization, against the shift between the training and test years);
  - patching (one token per segment of time steps instead of per step);
  - a learnable mask token instead of zeros;
  - a pooling head instead of flattening all the outputs;
  - a time-based validation split.
