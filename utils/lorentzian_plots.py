"""Plots and numeric tables for Lorentzian experiments."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_run(folder, mode):
    info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if info["mode"] != mode:
        raise ValueError(f"Expected {mode} results in {folder}")
    rows = []
    for index, params in enumerate(info["conditions"]):
        with np.load(folder / f"case_{index:03d}" / "observables.npz") as data:
            rows.append((params, dict(data)))
    return info, rows


def steady_reference(folder, conditions, burn_steps):
    if not (folder / "run.json").is_file():
        raise FileNotFoundError(f"Run lorentzian_steady_g.py first or pass --steady-dir: {folder}")
    info, rows = load_run(folder, "steady_g")
    if info["settings"]["burn_steps"] != burn_steps:
        raise ValueError("Steady and KNEEP runs must use the same burn_steps")
    fixed = {k: v for k, v in conditions[0].items() if k != "g"}
    reference = {p["g"]: data["reference_epr"] for p, data in rows
                 if all(p[k] == v for k, v in fixed.items())}
    missing = [p["g"] for p in conditions if p["g"] not in reference]
    if missing:
        raise ValueError(f"No matching steady reference for g={missing}, fixed parameters={fixed}")
    return reference


def sem(x):
    return x.std(axis=0, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.full(x.shape[1:], np.nan)


def plot_mean(ax, x, samples, label):
    values = np.stack(samples, axis=1)  # independent members first
    ax.errorbar(x, values.mean(axis=0), yerr=sem(values) if len(values) > 1 else None,
                fmt="o-", capsize=3, label=label)


def save(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / (name + ".png"), dpi=160)
    plt.close(fig)


def table(folder, name, header, rows):
    with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def plot_steady(folder, info, rows):
    fig, ax = plt.subplots()
    noises = sorted({p["D"] for p, _ in rows})
    gs = sorted({p["g"] for p, _ in rows})
    if gs[0] < 0 < gs[-1]:
        norm = matplotlib.colors.TwoSlopeNorm(vcenter=0., vmin=gs[0], vmax=gs[-1])
        cmap = plt.get_cmap("coolwarm")
    else:
        norm = matplotlib.colors.Normalize(gs[0] if len(gs)>1 else gs[0]-.5,
                                           gs[-1] if len(gs)>1 else gs[0]+.5)
        cmap = plt.get_cmap("viridis")
    diag, axes = plt.subplots(len(noises), 2, squeeze=False, sharex=True, sharey="col",
                             figsize=(10, 2.5 * len(noises) + 1.2), layout="constrained")
    diag.suptitle("Steady-state diagnostics   |   dashed vertical line: end of burn-in")
    summary = []
    for row, D in enumerate(noises):
        subset = sorted(((p, d) for p, d in rows if p["D"] == D), key=lambda item: item[0]["g"])
        plot_mean(ax, [p["g"] for p, _ in subset], [d["reference_epr"] for _, d in subset], f"D={D:g}")
        for p, d in subset:
            rate = d["reference_epr"]
            summary.append([D, p["ell"], p["g"], rate.mean(), sem(rate)])
            for panel, key in zip(axes[row], ("cluster_area", "spatial_variance")):
                samples = d[key]
                mean = samples.mean(axis=1)
                line, = panel.plot(d["time"], mean, color=cmap(norm(p["g"])), lw=1.2)
                if samples.shape[1] > 1:
                    spread = sem(samples.T)
                    panel.fill_between(d["time"], mean - spread, mean + spread, color=line.get_color(), alpha=.14)
        for panel, ylabel in zip(axes[row], ("Mean cluster area", "Spatial variance of density")):
            panel.axvline(info["settings"]["burn_steps"] * p["dt"], ls="--", color="0.45", label="burn-in ends")
            panel.set(ylabel=ylabel, title=f"D={D:g}")
            if row == len(noises) - 1:
                panel.set_xlabel("Time")
    scale = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    ticks = gs if len(gs) <= 7 else [gs[i] for i in np.linspace(0, len(gs)-1, 7).round().astype(int)]
    diag.colorbar(scale, ax=axes.ravel().tolist(), location="bottom", ticks=ticks,
                  label="Coupling g", shrink=.75, aspect=50, pad=.03)
    versus_D, d_axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for g in gs:
        series = sorted((D, mean, err) for D, _, coupling, mean, err in summary if coupling == g)
        x, y, errors = np.array(series).T
        d_axis.errorbar(x, y, yerr=errors if np.isfinite(errors).any() else None,
                        fmt="o-", ms=3.5, lw=1.3, capsize=2, color=cmap(norm(g)))
    d_axis.set(xlabel="Noise strength D", ylabel="Stationary active EPR (EP / time)")
    versus_D.colorbar(scale, ax=d_axis, ticks=ticks, label="Coupling g")
    versus_D.savefig(folder / "epr_vs_D.png", dpi=160)
    plt.close(versus_D)
    ax.set(xlabel="g", ylabel="Stationary active EPR (EP / time)")
    ax.legend()
    save(fig, folder, "epr_vs_g")
    diag.savefig(folder / "steady_diagnostics.png", dpi=160)
    plt.close(diag)
    table(folder, "epr_vs_g", ["D", "ell", "g", "reference_epr", "trajectory_sem"], summary)


def plot_spectra(folder, rows):
    fig, ax = plt.subplots()
    summary = []
    for p, data in sorted(rows, key=lambda item: item[0]["ell"]):
        samples = data["shell_epr"]
        radii = np.arange(samples.shape[1])
        plot_mean(ax, radii, samples.T, f'ell={p["ell"]:g}')
        summary.extend((p["g"], p["D"], p["ell"], r, m, s)
                       for r, m, s in zip(radii, samples.mean(axis=0), sem(samples)))
    ax.axhline(0, color="0.6", lw=.8)
    ax.set(xlabel="Chebyshev shell R (lattice cells)", ylabel="Ensemble mean shell EPR (EP / time)",
           title=f'KNEEP shell spectrum at g={rows[0][0]["g"]:g}')
    ax.legend()
    save(fig, folder, "ensemble_epr_spectra")
    table(folder, "ensemble_epr_spectra", ["g", "D", "ell", "R", "shell_epr", "trajectory_sem"], summary)


def ratio(numerator, denominator):
    return numerator / denominator if denominator != 0 else np.nan


def plot_recovery(folder, rows, reference):
    rows = sorted(rows, key=lambda item: item[0]["g"])
    gs = [p["g"] for p, _ in rows]
    fig, (ax, ratios) = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
    grid = sorted(reference)
    plot_mean(ax, grid, [reference[g] for g in grid], "Steady reference")
    total, local, distant, summary = [], [], [], []
    for p, d in rows:
        shell = d["shell_epr"]
        total.append(shell.sum(axis=1))
        local.append(shell[:, :2].sum(axis=1))
        distant.append(shell[:, 2:].sum(axis=1))
        t, l, far = total[-1].mean(), local[-1].mean(), distant[-1].mean()
        ref = reference[p["g"]].mean()
        summary.append((p["g"], p["D"], p["ell"], ref, t, l, far, ratio(t, ref), ratio(l, t)))
    for samples, label in ((total, "KNEEP total"), (local, "KNEEP R ≤ 1"), (distant, "KNEEP R ≥ 2")):
        plot_mean(ax, gs, samples, label)
    ratios.plot(gs, [r[-2] for r in summary], "o-", label="KNEEP total / steady reference")
    ratios.plot(gs, [r[-1] for r in summary], "s--", label="Local / KNEEP total")
    ratios.axhline(1, color="0.6", lw=.8)
    ratios.set(xlabel="g", ylabel="Signed fraction")
    ax.set(ylabel="Ensemble mean EPR (EP / time)", title=f'ell={p["ell"]:g}, D={p["D"]:g}')
    ax.legend()
    ratios.legend()
    save(fig, folder, "epr_recovery_vs_g")
    table(folder, "epr_recovery_vs_g",
          ["g", "D", "ell", "steady_reference", "kneep_total", "R_le_1", "R_ge_2",
           "total_over_reference", "local_over_total"], summary)


def render(folder, mode, steady_dir=None):
    info, rows = load_run(folder, mode)
    if mode == "steady_g":
        plot_steady(folder, info, rows)
    elif mode == "kneep_g":
        reference = steady_reference(steady_dir, info["conditions"], info["settings"]["burn_steps"])
        plot_recovery(folder, rows, reference)
    else:
        plot_spectra(folder, rows)
        if mode == "kneep_single":
            _, d = rows[0]
            fig, (loss, rates) = plt.subplots(1, 2, figsize=(9, 3.5))
            loss.plot(d["iterations"], d["train_loss"], label="train")
            loss.plot(d["iterations"], d["validation_loss"], label="validation")
            loss.set(xlabel="Optimizer update", ylabel="Loss")
            loss.legend()
            for i, values in enumerate((d["reference_epr"], d["shell_epr"].sum(axis=1))):
                rates.plot(np.full(values.shape, i), values, ".", alpha=.45, color="C0")
                rates.plot(i, values.mean(), "k_")
            rates.set(xticks=[0, 1], xticklabels=["Midpoint", "KNEEP"], ylabel="Held-out EPR (EP / time)")
            save(fig, folder, "single_training")
