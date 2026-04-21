"""
Self-Pruning Neural Network for CIFAR-10
=========================================

This script implements a feed-forward neural network that learns to prune itself
during training. Each weight is associated with a learnable "gate" parameter
(a scalar in [0, 1]) that modulates the weight's contribution. An L1 sparsity
penalty on the gate values encourages the network to zero out unimportant
connections, yielding a sparse architecture without a separate post-training
pruning step.

Author : [Your Name]
Date   : April 2026

Requirements:
    pip install torch torchvision matplotlib tqdm
"""

import os
import math
import argparse
from typing import List, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# ──────────────────────────────────────────────────────────────────────────────
# PART 1 — PrunableLinear Layer
# ──────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """A fully-connected layer with learnable per-weight gate parameters.

    Each weight w_ij has an associated gate score g_ij.  During the forward
    pass the gate scores are passed through a Sigmoid to produce gates in
    [0, 1], and the effective weight becomes  w_ij * σ(g_ij).

    When the sparsity regulariser drives σ(g_ij) → 0, that connection is
    effectively "pruned" from the network.

    Parameters
    ----------
    in_features  : int – size of each input sample
    out_features : int – size of each output sample
    bias         : bool – if True, adds an additive bias (default True)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight & bias ──────────────────────────────────────────────
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        # Gate scores — same shape as weight ──────────────────────────────────
        # Initialised at 0.0 so that sigmoid(gate_scores) = 0.5 at the start.
        # This neutral starting point allows the L1 penalty to push unimportant
        # gates toward 0 more quickly than starting at a high value like 3.0.
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Kaiming uniform for weights; neutral init for gates."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        # Start gates "open" so the network trains normally at first
        nn.init.constant_(self.gate_scores, 3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with gated weights.

        1. Compute gates = σ(gate_scores)           — shape (out, in)
        2. Compute pruned_weights = weight * gates   — element-wise
        3. Return  x @ pruned_weights^T + bias       — standard linear op
        """
        gates = torch.sigmoid(self.gate_scores)                # [out, in]
        pruned_weights = self.weight * gates                   # [out, in]
        return F.linear(x, pruned_weights, self.bias)          # [batch, out]

    def get_gate_values(self) -> torch.Tensor:
        """Return the current gate values σ(gate_scores) (detached)."""
        return torch.sigmoid(self.gate_scores).detach()

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}")


# ──────────────────────────────────────────────────────────────────────────────
# PART 2 — Sparsity Regularisation Loss
# ──────────────────────────────────────────────────────────────────────────────

def compute_sparsity_loss(model: nn.Module) -> torch.Tensor:
    """Compute the L1 norm of all gate values across every PrunableLinear layer.

    Since gates = σ(gate_scores) ∈ (0, 1), the L1 norm is simply the sum of
    all gate values.  Minimising this sum pushes gates toward 0, effectively
    pruning the corresponding weights.

    Returns
    -------
    sparsity_loss : torch.Tensor (scalar, with grad)
    """
    sparsity_loss = torch.tensor(0.0, device=next(model.parameters()).device)
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            sparsity_loss = sparsity_loss + gates.sum()
    return sparsity_loss


def compute_sparsity_stats(model: nn.Module,
                           threshold: float = 1e-2) -> Dict[str, float]:
    """Compute sparsity statistics for the entire model.

    Parameters
    ----------
    model     : nn.Module – model containing PrunableLinear layers
    threshold : float – gate value below this is considered "pruned"

    Returns
    -------
    dict with keys:
        total_weights   – total number of gated weights
        pruned_weights  – number of gates below threshold
        sparsity_pct    – percentage of pruned weights
        mean_gate       – mean gate value
    """
    total = 0
    pruned = 0
    all_gates: List[torch.Tensor] = []

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gate_values()
            total += gates.numel()
            pruned += (gates < threshold).sum().item()
            all_gates.append(gates.cpu().flatten())

    all_gates_cat = torch.cat(all_gates)
    return {
        "total_weights": total,
        "pruned_weights": int(pruned),
        "sparsity_pct": 100.0 * pruned / total if total > 0 else 0.0,
        "mean_gate": all_gates_cat.mean().item(),
        "all_gates": all_gates_cat,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Neural Network Architecture
# ──────────────────────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """A feed-forward network for CIFAR-10 using PrunableLinear layers.

    Architecture
    ------------
    Flatten -> PrunableLinear(3072, 512) -> BN -> ReLU -> Dropout
            -> PrunableLinear( 512, 256) -> BN -> ReLU -> Dropout
            -> PrunableLinear( 256, 128) -> BN -> ReLU -> Dropout
            -> PrunableLinear( 128,  10)

    Batch-norm and dropout are applied for stable training; they operate on
    activations and do not interfere with the gating mechanism on weights.
    """

    def __init__(self, dropout_rate: float = 0.2):
        super().__init__()
        self.flatten = nn.Flatten()

        self.fc1 = PrunableLinear(3 * 32 * 32, 512)
        self.bn1 = nn.BatchNorm1d(512)

        self.fc2 = PrunableLinear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)

        self.fc3 = PrunableLinear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)

        self.fc4 = PrunableLinear(128, 10)

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)

        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc4(x)
        return x


# ──────────────────────────────────────────────────────────────────────────────
# PART 3 — Training and Evaluation
# ──────────────────────────────────────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128,
                        num_workers: int = 0,
                        data_dir: str = "./data") -> Tuple[DataLoader, DataLoader]:
    """Return CIFAR-10 train and test DataLoaders with standard augmentation."""
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train)
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers)
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers)

    return train_loader, test_loader


@torch.no_grad()
def evaluate(model: nn.Module,
             loader: DataLoader,
             device: torch.device) -> float:
    """Compute top-1 accuracy on *loader*."""
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return 100.0 * correct / total


def train_one_epoch(model: nn.Module,
                    loader: DataLoader,
                    optimizer: optim.Optimizer,
                    device: torch.device,
                    lam: float) -> Tuple[float, float]:
    """Train for one epoch and return (avg classification loss, avg total loss)."""
    model.train()
    running_cls_loss = 0.0
    running_total_loss = 0.0
    n_batches = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        cls_loss = F.cross_entropy(outputs, labels)
        sparsity_loss = compute_sparsity_loss(model)
        total_loss = cls_loss + lam * sparsity_loss

        total_loss.backward()
        optimizer.step()

        running_cls_loss += cls_loss.item()
        running_total_loss += total_loss.item()
        n_batches += 1

    return running_cls_loss / n_batches, running_total_loss / n_batches


def run_experiment(lam: float,
                   epochs: int = 30,
                   batch_size: int = 128,
                   lr: float = 1e-3,
                   device: torch.device = None,
                   data_dir: str = "./data",
                   verbose: bool = True) -> Dict:
    """Run a full training experiment for a given λ value.

    Returns
    -------
    dict with keys: lambda, test_accuracy, sparsity_pct, all_gates, history
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if verbose:
        print(f"\n{'='*70}")
        print(f"  Experiment: lambda = {lam}")
        print(f"  Device: {device} | Epochs: {epochs} | LR: {lr}")
        print(f"{'='*70}")

    train_loader, test_loader = get_cifar10_loaders(
        batch_size=batch_size, data_dir=data_dir)

    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"epoch": [], "cls_loss": [], "total_loss": [],
               "test_acc": [], "sparsity": []}

    for epoch in range(1, epochs + 1):
        cls_loss, total_loss = train_one_epoch(
            model, train_loader, optimizer, device, lam)
        scheduler.step()

        test_acc = evaluate(model, test_loader, device)
        stats = compute_sparsity_stats(model)

        history["epoch"].append(epoch)
        history["cls_loss"].append(cls_loss)
        history["total_loss"].append(total_loss)
        history["test_acc"].append(test_acc)
        history["sparsity"].append(stats["sparsity_pct"])

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"CE Loss: {cls_loss:.4f} | "
                  f"Total Loss: {total_loss:.4f} | "
                  f"Test Acc: {test_acc:.2f}% | "
                  f"Sparsity: {stats['sparsity_pct']:.1f}%")

    # Final evaluation
    final_acc = evaluate(model, test_loader, device)
    final_stats = compute_sparsity_stats(model)

    if verbose:
        print(f"\n  -- Final Results --")
        print(f"  Test Accuracy : {final_acc:.2f}%")
        print(f"  Sparsity      : {final_stats['sparsity_pct']:.1f}% "
              f"({final_stats['pruned_weights']}/{final_stats['total_weights']} "
              f"weights pruned)")
        print(f"  Mean Gate     : {final_stats['mean_gate']:.4f}")

    return {
        "lambda": lam,
        "test_accuracy": final_acc,
        "sparsity_pct": final_stats["sparsity_pct"],
        "all_gates": final_stats["all_gates"],
        "history": history,
        "model": model,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Visualisation Utilities
# ──────────────────────────────────────────────────────────────────────────────

def plot_gate_distribution(all_gates: torch.Tensor,
                           lam: float,
                           save_path: str = None) -> None:
    """Plot a histogram of gate values for a trained model.

    A successful pruning result will show a large spike near 0 and a second
    cluster of values away from 0.
    """
    gates_np = all_gates.numpy()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(gates_np, bins=100, color="#4C72B0", edgecolor="white",
            linewidth=0.5, alpha=0.85)
    ax.set_xlabel("Gate Value  sigmoid(g)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Distribution of Gate Values  (lambda = {lam})", fontsize=14)
    ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2,
               label="Pruning threshold (0.01)")
    ax.legend(fontsize=10)
    ax.set_xlim(-0.02, 1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"  -> Gate distribution plot saved to {save_path}")
    plt.show()


def plot_training_curves(results: List[Dict], save_path: str = None) -> None:
    """Plot test accuracy and sparsity over epochs for all experiments."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for res in results:
        h = res["history"]
        label = f"lam={res['lambda']}"
        axes[0].plot(h["epoch"], h["test_acc"], label=label, linewidth=1.5)
        axes[1].plot(h["epoch"], h["sparsity"], label=label, linewidth=1.5)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_title("Test Accuracy vs. Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparsity (%)")
    axes[1].set_title("Sparsity vs. Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"  -> Training curves plot saved to {save_path}")
    plt.show()


def plot_all_gate_distributions(results: List[Dict],
                                save_path: str = None) -> None:
    """Side-by-side gate distribution histograms for all lambda values."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]

    for i, res in enumerate(results):
        gates_np = res["all_gates"].numpy()
        ax = axes[i]
        ax.hist(gates_np, bins=100, color=colors[i % len(colors)],
                edgecolor="white", linewidth=0.5, alpha=0.85)
        ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2,
                   label="Threshold (0.01)")
        ax.set_xlabel("Gate Value  sigmoid(g)", fontsize=11)
        if i == 0:
            ax.set_ylabel("Count", fontsize=11)
        ax.set_title(f"lambda = {res['lambda']}\n"
                     f"Acc={res['test_accuracy']:.1f}%  "
                     f"Sparsity={res['sparsity_pct']:.1f}%",
                     fontsize=11)
        ax.set_xlim(-0.02, 1.02)
        ax.legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"  -> Combined gate distributions saved to {save_path}")
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# Main Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Self-Pruning Neural Network on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Number of training epochs (default: 30)")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Batch size (default: 128)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate (default: 1e-3)")
    parser.add_argument("--lambdas", type=float, nargs="+",
                        default=[1e-4, 1e-3, 1e-2],
                        help="Lambda values to test (default: 1e-4 1e-3 1e-2)")
    parser.add_argument("--data-dir", type=str, default="./data",
                        help="Directory for CIFAR-10 data (default: ./data)")
    parser.add_argument("--output-dir", type=str, default="./results",
                        help="Directory for plots (default: ./results)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Run experiments for each λ value ────────────────────────────────────────
    all_results: List[Dict] = []
    for lam in args.lambdas:
        result = run_experiment(
            lam=lam,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            data_dir=args.data_dir,
        )
        all_results.append(result)

    # ── Summary Table ────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  SUMMARY OF RESULTS")
    print(f"{'='*70}")
    print(f"  {'Lambda':<12} {'Test Accuracy':<16} {'Sparsity (%)':<14}")
    print(f"  {'-'*12} {'-'*16} {'-'*14}")
    for res in all_results:
        print(f"  {res['lambda']:<12.1e} {res['test_accuracy']:<16.2f} "
              f"{res['sparsity_pct']:<14.1f}")
    print()

    # ── Plots ────────────────────────────────────────────────────────────────
    # 1. Training curves
    plot_training_curves(
        all_results,
        save_path=os.path.join(args.output_dir, "training_curves.png"))

    # 2. Gate distribution for all experiments (combined)
    plot_all_gate_distributions(
        all_results,
        save_path=os.path.join(args.output_dir, "gate_distributions.png"))

    # 3. Individual gate distribution for the best model
    # "Best" is defined as the model with highest accuracy among those
    # achieving at least 30% sparsity; if none qualifies, take highest acc.
    qualified = [r for r in all_results if r["sparsity_pct"] >= 30.0]
    best = max(qualified if qualified else all_results,
               key=lambda r: r["test_accuracy"])
    plot_gate_distribution(
        best["all_gates"], best["lambda"],
        save_path=os.path.join(args.output_dir,
                               f"best_gate_dist_lambda_{best['lambda']}.png"))

    print("Done.  All plots saved to:", args.output_dir)


if __name__ == "__main__":
    main()
