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


def plot_recovery(folder, rows, reference, reference_label="Active only"):
    rows = sorted(rows, key=lambda item: item[0]["g"])
    gs = np.array([p["g"] for p, _ in rows])
    groups = [np.stack((d["shell_epr"][:, :2].sum(1), d["shell_epr"][:, 2],
                        d["shell_epr"][:, 3:].sum(1)), axis=1) for _, d in rows]
    means = np.array([x.mean(0) for x in groups])
    labels = ["KNEEP R ≤ 1", "KNEEP R = 2", "KNEEP R ≥ 3"]
    colors = ["#66c2a5", "#fc8d62", "#8da0cb"]
    fig, ax = plt.subplots(figsize=(9, 5))
    # Signed contributions cannot partition the area below total without overlap.
    # Stack positive and negative parts separately in that case, preserving signs.
    positive, negative = np.zeros(len(gs)), np.zeros(len(gs))
    for j, (label, color) in enumerate(zip(labels, colors)):
        values = means[:, j]
        upper = positive + np.maximum(values, 0)
        lower = negative + np.minimum(values, 0)
        ax.fill_between(gs, positive, upper, color=color, alpha=.75, label=label)
        ax.fill_between(gs, negative, lower, color=color, alpha=.75)
        positive, negative = upper, lower
    totals = [d['shell_epr'].sum(1) for _, d in rows]
    ax.errorbar(gs, [x.mean() for x in totals],
                yerr=[sem(x) for x in totals] if all(len(x)>1 for x in totals) else None,
                fmt='o-', color='black', label='KNEEP total', capsize=3)
    refs = [reference[g] for g in gs]
    ax.errorbar(gs, [x.mean() for x in refs],
                yerr=[sem(x) for x in refs] if all(len(x)>1 for x in refs) else None,
                fmt='s--', color='#d62728', label=reference_label, capsize=3)
    ax.axhline(0, color='0.5', lw=.7)
    ax.set(xlabel='g', ylabel='Ensemble mean EPR (EP / time)')
    if np.any(means < 0):
        ax.set_title('Signed contributions: positive/negative stacks; black line is net total')
    ax.legend()
    save(fig, folder, 'epr_recovery_vs_g')
    fig, ax = plt.subplots()
    ratios = [ratio(t.mean(), r.mean()) for t, r in zip(totals, refs)]
    ax.plot(gs, ratios, 'o-')
    ax.axhline(1, color='0.5', ls='--')
    ax.set(xlabel='g', ylabel='KNEEP total / active-only reference')
    save(fig, folder, 'pred_true_ratio_vs_g')
    table(folder, 'epr_recovery_vs_g',
          ['g', 'D', 'ell', 'active_only', 'kneep_total', 'R_le_1', 'R_eq_2', 'R_ge_3',
           'R_le_2', 'pred_true_ratio'],
          [[p['g'], p['D'], p['ell'], refs[i].mean(), totals[i].mean(), *means[i],
            means[i,:2].sum(), ratios[i]] for i, (p, _) in enumerate(rows)])


def plot_g_spectra(folder, rows):
    rows = sorted(rows, key=lambda item: item[0]['g'])
    gs = np.array([p['g'] for p, _ in rows])
    radii = np.arange(rows[0][1]['shell_epr'].shape[1])
    means = np.array([d['shell_epr'].mean(0) for _, d in rows])
    errors = np.array([sem(d['shell_epr']) for _, d in rows])
    normalized = np.full_like(means, np.nan)
    total = means.sum(1, keepdims=True)
    np.divide(means, total, out=normalized, where=np.abs(total)>1e-12)
    for name, values, ylabel in [('spectra_overlay', means, 'Branch EPR'),
                                 ('spectra_normalized', normalized, 'Branch mean / predicted total mean')]:
        fig, ax = plt.subplots()
        for i, g in enumerate(gs):
            ax.plot(radii, values[i], 'o-', label=f'g={g:g}')
        ax.axhline(0, color='0.6', lw=.7)
        ax.set(xlabel='Shell R', ylabel=ylabel)
        ax.legend()
        save(fig, folder, name)
    fig, ax = plt.subplots()
    scale = max(float(np.max(np.abs(means))), 1e-12)
    heat = ax.imshow(means, aspect='auto', cmap='coolwarm', vmin=-scale, vmax=scale)
    ax.set(xticks=radii, yticks=np.arange(len(gs)), yticklabels=[f'{g:g}' for g in gs],
           xlabel='Shell R', ylabel='g')
    fig.colorbar(heat, ax=ax, label='Mean branch EPR')
    save(fig, folder, 'spectra_heatmap')
    table(folder, 'spectra', ['g', 'R', 'mean_epr', 'trajectory_sem', 'fraction_of_pred_total'],
          [[g, r, means[i,r], errors[i,r], normalized[i,r]] for i,g in enumerate(gs) for r in radii])
    # Flat long-form samples support varying trajectory counts without object arrays.
    samples = [[g, member, r, value] for g, (_, d) in zip(gs, rows)
               for member, spectrum in enumerate(d['shell_epr']) for r, value in enumerate(spectrum)]
    table(folder, 'spectra_samples', ['g', 'member', 'R', 'epr'], samples)
    np.savez(folder/'spectra.npz', g=gs, radius=radii, mean=means, sem=errors,
             fraction_of_pred_total=normalized, samples=np.asarray(samples))


def plot_saved_cases(folder, info, rows):
    index_rows = []
    for i, (p, d) in enumerate(rows):
        case = folder / f"case_{i:03d}"
        if (case / "source_distance_reference.npz").exists():
            from utils.lorentzian_reference import render_reference
            render_reference(case)
        index_rows.append([case.name, p['g'], p['ell'], p['D'],
                           d['reference_epr'].mean(), d['shell_epr'].sum(1).mean()])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(d['iterations'], d['train_loss'], label='Train')
        axes[0].plot(d['iterations'], d['validation_loss'], label='Validation')
        axes[0].set(xlabel='Optimizer update', ylabel='Loss')
        axes[0].legend()
        shells = d['shell_epr']
        plot_mean(axes[1], np.arange(shells.shape[1]), shells.T, 'Predicted branch EPR')
        axes[1].set(xlabel='Shell R', ylabel='EPR')
        save(fig, case, 'loss_and_branch_average')
        fig, ax = plt.subplots()
        plot_mean(ax, np.arange(shells.shape[1]), shells.T, f"g={p['g']:g}")
        ax.set(xlabel='Shell R', ylabel='Branch EPR')
        ax.legend()
        save(fig, case, 'spectrum')
        np.savez(case/'spectrum.npz', g=p['g'], radius=np.arange(shells.shape[1]),
                 samples=shells, mean=shells.mean(0), sem=sem(shells))
        for split in ('train', 'validation', 'test'):
            path = case / f'{split}_diagnostics.npz'
            if path.exists():
                with np.load(path) as diag:
                    fig, ax = plt.subplots()
                    ax.plot(diag['time'], diag['spatial_variance'].T, alpha=.4)
                    ax.set(xlabel='Production time', ylabel='Spatial field variance', title=split)
                    save(fig, case, f'{split}_field_fluctuation')
        path = case / 'evaluation.npz'
        if path.exists():
            with np.load(path) as ev:
                rates = ev['branch_ep_increments'] / float(ev['frame_dt'])
                fluctuation = rates.var(axis=1).mean(axis=0)
                fig, ax = plt.subplots()
                ax.plot(np.arange(len(fluctuation)), fluctuation, 'o-')
                ax.set(xlabel='Shell R', ylabel='Mean within-trajectory variance of branch EPR')
                save(fig, case, 'branch_fluctuation')
                table(case, 'branch_statistics', ['R', 'mean_epr', 'trajectory_sem', 'temporal_variance'],
                      zip(range(len(fluctuation)), shells.mean(0), sem(shells), fluctuation))
    table(folder, 'case_index', ['case', 'g', 'ell', 'D', 'active_epr', 'predicted_epr'], index_rows)


def render(folder, mode, steady_dir=None):
    info, rows = load_run(folder, mode)
    if mode != "steady_g":
        plot_saved_cases(folder, info, rows)
    if mode == "steady_g":
        plot_steady(folder, info, rows)
    elif mode == "kneep_g":
        reference = {p["g"]: data["reference_epr"] for p, data in rows}
        label = "Active only (held-out)"
        if steady_dir is not None:
            reference = steady_reference(steady_dir, info["conditions"], info["settings"]["burn_steps"])
            label = "External steady reference"
        plot_recovery(folder, rows, reference, label)
        plot_g_spectra(folder, rows)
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
