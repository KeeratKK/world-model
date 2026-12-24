"""Paired bootstrap comparison of two or more models' rollouts (worldmodel/eval/bootstrap.py).

Usage:
    python scripts/drift_anatomy.py --rollouts-only --split test --out <dir> --runs ...   # per-window rollouts
    python scripts/bootstrap_compare.py --dir <dir> --a <run name> --b <run name> [<run name> ...]

Errors are capped as in horizon_summary (a missing object = the cap). Writes <dir>/bootstrap.md.
"""

import argparse
from pathlib import Path

import numpy as np

from worldmodel.data.episodes import load_manifest
from worldmodel.eval.bootstrap import paired_bootstrap
from worldmodel.eval.horizon import MAX_ERR_PX, position_errors


def load_errors(path, num_episodes):
    """{"agent": (E, W, H+1), "ball": ...} capped errors, plus the true states and the split."""
    z = np.load(path)
    M = len(z["true"])
    assert M % num_episodes == 0, f"{path}: {M} windows for {num_episodes} episodes"
    errs = {}
    for body, e in position_errors(z["pred"], z["true"]).items():
        e = np.minimum(np.where(np.isnan(e), MAX_ERR_PX, e), MAX_ERR_PX)
        # make_burn_in_windows orders by start time, then episode: (W, E, H+1) -> (E, W, H+1)
        errs[body] = e.reshape(M // num_episodes, num_episodes, -1).swapaxes(0, 1)
    return errs, z["true"], str(z["split"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", nargs="+", required=True)
    p.add_argument("--data", default="data/v2")
    p.add_argument("--steps", type=int, nargs="+", default=[1, 5, 10, 25, 50])
    p.add_argument("--resamples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    split = str(np.load(a.dir / f"preds_{a.a}.npz")["split"])
    E = len(load_manifest(a.data)["splits"][split]["files"])
    err_a, true_a, _ = load_errors(a.dir / f"preds_{a.a}.npz", E)
    lines = [f"# {a.a}: paired bootstrap over {E} {split} episodes", "",
             "Difference of median errors in px [95% CI]; negative = this model is better.", ""]
    for name in a.b:
        err_b, true_b, split_b = load_errors(a.dir / f"preds_{name}.npz", E)
        assert split_b == split and np.array_equal(true_a, true_b), f"{name}: rollouts are for other windows"
        lines += [f"## vs {name}", "", "| k | agent | ball |", "|---|---|---|"]
        for k in a.steps:
            cells = []
            for body in ("agent", "ball"):
                r = paired_bootstrap(err_a[body][:, :, k], err_b[body][:, :, k], a.resamples, seed=a.seed)
                tie = " (includes 0)" if r["lo"] <= 0 <= r["hi"] else ""
                cells.append(f"{r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]{tie}")
            lines.append(f"| {k} | " + " | ".join(cells) + " |")
        lines.append("")
    (a.dir / "bootstrap.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
