"""
@file plot_losses.py
@brief Plot the training and validation loss written by train_gpt.py.

Reads <log_dir>/losses.csv (columns: step, tokens, epoch, split, loss, lr) and
saves <log_dir>/losses.png with two panels:
  1. loss: raw training loss (faint), smoothed training loss, validation loss,
     with dashed lines at epoch boundaries;
  2. learning rate.

Usage:
    python plot_losses.py                         # log_test/
    python plot_losses.py --log_dir log           # the full run
    python plot_losses.py --x epoch --ymax 6      # epochs on the x-axis, zoom in
    python plot_losses.py --show                  # also open a window
"""

import argparse
import math
import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# colors (validated categorical pair: blue / orange) and text/grid inks
TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e5e5e5"


def smooth(values, window):
    """
    @brief Centered moving average.

    Centered (each point averages the window around it), so unlike an
    exponential moving average the smoothed curve does not lag behind the
    raw one. Near the ends the window shrinks to the points available.

    @param values  pandas Series.
    @param window  Window size in steps; 1 = no smoothing.
    @return        pandas Series of smoothed values, same length as values.
    """
    return values.rolling(window, center=True, min_periods=1).mean()


def format_tokens(x, _pos=None):
    """
    @brief Axis label for a token count: 500K, 50M, 1.5B.
    @param x  Number of tokens.
    @return   Short string.
    """
    for div, suffix in [(1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if abs(x) >= div:
            return f"{x / div:g}{suffix}"
    return f"{x:g}"


def style_axis(ax):
    """
    @brief Recessive axes: light grid, no top/right spines, secondary-ink ticks.
    @param ax  Matplotlib axis.
    """
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)


def main():
    """
    @brief Read losses.csv, draw the plot and save it next to the CSV.
    """
    parser = argparse.ArgumentParser(description="Plot train/val loss from train_gpt.py")
    parser.add_argument("--log_dir", default=os.path.join(SCRIPT_DIR, "log_test"),
                        help="directory with losses.csv (default: log_test)")
    parser.add_argument("--x", choices=["tokens", "epoch", "step"], default="tokens",
                        help="x-axis (default: tokens)")
    parser.add_argument("--smooth", type=int, default=None,
                        help="moving-average window for the training loss in steps, "
                             "1 = none (default: 2%% of the steps, odd, at least 1)")
    parser.add_argument("--ymin", type=float, default=None, help="lower limit of the loss axis")
    parser.add_argument("--ymax", type=float, default=None, help="upper limit of the loss axis")
    parser.add_argument("--show", action="store_true", help="also show the plot in a window")
    args = parser.parse_args()

    csv_path = os.path.join(args.log_dir, "losses.csv")
    df = pd.read_csv(csv_path)
    train = df[df["split"] == "train"].sort_values("tokens")
    val = df[df["split"] == "val"].sort_values("tokens")
    assert len(train) > 0, f"no training rows in {csv_path}"

    # x values. tokens and epoch line up train and val exactly; step is off by one
    # (a train row at step s is after s+1 steps, a val row at step s after s steps)
    xcol = args.x
    x_train, x_val = train[xcol], val[xcol]

    fig, (ax_loss, ax_lr) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
    )

    # ---- loss panel ----
    ax_loss.plot(x_train, train["loss"], color=TRAIN_COLOR, linewidth=1, alpha=0.25,
                 label="_raw train")
    window = args.smooth if args.smooth is not None else max(1, (len(train) // 50) | 1)
    smoothed = smooth(train["loss"], window)
    ax_loss.plot(x_train, smoothed, color=TRAIN_COLOR, linewidth=2,
                 label=f"train ({window}-step average)" if window > 1 else "train")
    if len(val) > 0:
        ax_loss.plot(x_val, val["loss"], color=VAL_COLOR, linewidth=2, marker="o",
                     markersize=4, label="validation")

    # epoch boundaries (whole epochs reached during training)
    last_epoch = train["epoch"].iloc[-1]
    for e in range(1, math.floor(last_epoch + 1e-9) + 1):
        # convert epoch e to the chosen x-axis through the train rows
        row = train.iloc[(train["epoch"] - e).abs().argmin()]
        xe = e if xcol == "epoch" else row[xcol]
        for ax in (ax_loss, ax_lr):
            ax.axvline(xe, color=TEXT_SECONDARY, linewidth=1, linestyle="--", alpha=0.6)
        ax_loss.text(xe, 1.0, f" epoch {e}", transform=ax_loss.get_xaxis_transform(),
                     va="top", ha="left", fontsize=8, color=TEXT_SECONDARY)

    # direct label on the final validation loss
    if len(val) > 0:
        last = val.iloc[-1]
        ax_loss.annotate(f"{last['loss']:.3f}", (last[xcol], last["loss"]),
                         xytext=(6, 6), textcoords="offset points",
                         fontsize=9, color=TEXT_PRIMARY)

    ax_loss.set_ylim(args.ymin, args.ymax)
    ax_loss.set_ylabel("loss")
    ax_loss.legend(frameon=False, loc="upper right", labelcolor=TEXT_PRIMARY, fontsize=9)
    run_name = os.path.basename(os.path.normpath(args.log_dir))
    ax_loss.set_title(f"GPT-2 (124M) loss: {run_name}", loc="left", fontsize=12,
                      color=TEXT_PRIMARY)
    style_axis(ax_loss)

    # ---- learning-rate panel ----
    ax_lr.plot(x_train, train["lr"], color=TEXT_SECONDARY, linewidth=1.5)
    ax_lr.set_ylabel("learning rate")
    ax_lr.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}"))
    ax_lr.set_xlabel({"tokens": "training tokens", "epoch": "epoch", "step": "step"}[xcol])
    if xcol == "tokens":
        ax_lr.xaxis.set_major_formatter(FuncFormatter(format_tokens))
    style_axis(ax_lr)

    out_path = os.path.join(args.log_dir, "losses.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"saved {out_path}")

    # summary in the terminal
    print(f"train: {len(train)} steps, last loss {train['loss'].iloc[-1]:.4f}, "
          f"smoothed {smoothed.iloc[-1]:.4f}")
    if len(val) > 0:
        best = val.loc[val["loss"].idxmin()]
        print(f"val:   last loss {val['loss'].iloc[-1]:.4f}, "
              f"best {best['loss']:.4f} at step {int(best['step'])} (epoch {best['epoch']:.2f})")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
