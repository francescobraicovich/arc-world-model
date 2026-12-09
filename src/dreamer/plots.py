"""Plots produced at the end of a run. Matplotlib is imported lazily, on use."""
import numpy as np

from src.dreamer.metrics import r2_score


def reward_scatter(y_true, y_pred, path, subset_size=3000):
    """Predicted against true reward, on a random subset so the figure stays readable."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y_true = y_true.detach().cpu()
    y_pred = y_pred.detach().cpu()
    total = len(y_true)
    shown = min(subset_size, total)
    chosen = np.random.default_rng(42).choice(total, shown, replace=False)
    true_subset, pred_subset = y_true[chosen].numpy(), y_pred[chosen].numpy()

    figure, axes = plt.subplots(figsize=(10, 9))
    axes.scatter(true_subset, pred_subset, alpha=0.6, s=18, edgecolors="none")
    limits = [min(true_subset.min(), pred_subset.min()), max(true_subset.max(), pred_subset.max())]
    axes.plot(limits, limits, "r--", linewidth=2, label="perfect prediction")
    axes.set_xlabel("true reward")
    axes.set_ylabel("predicted reward")
    axes.set_title(f"Reward prediction on the validation split ({shown:,} of {total:,} points)")
    axes.legend()
    axes.grid(True, alpha=0.3)
    axes.text(0.05, 0.95, f"R² (all points) = {r2_score(y_true, y_pred):.4f}",
              transform=axes.transAxes, verticalalignment="top",
              bbox=dict(boxstyle="round,pad=0.4", facecolor="lightblue", alpha=0.9))
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return path
