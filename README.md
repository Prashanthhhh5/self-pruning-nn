# Self-Pruning Neural Network for CIFAR-10

A neural network that learns to prune itself during training by associating each weight with a learnable gate parameter. An L1 sparsity penalty on the gates drives unimportant connections to zero, yielding a sparse architecture without post-training pruning.

## Quick Start

```bash
pip install -r requirements.txt
python self_pruning_network.py
```

## Key Concepts

- **PrunableLinear Layer** — Custom `nn.Module` where each weight has a companion gate score. Gates are sigmoid-activated and element-wise multiplied with weights.
- **Sparsity Loss** — L1 norm of all gate values, added to the classification loss with weight λ.
- **Self-Pruning** — The optimizer jointly learns which weights to keep (gates → 1) and which to discard (gates → 0).

## Results

See [REPORT.md](REPORT.md) for full analysis, results table, and gate distribution plots.

## Project Structure

```
├── self_pruning_network.py   # Complete implementation (single file)
├── REPORT.md                 # Analysis report
├── requirements.txt          # Dependencies
├── data/                     # CIFAR-10 (auto-downloaded)
└── results/                  # Output plots
```

## License

MIT
