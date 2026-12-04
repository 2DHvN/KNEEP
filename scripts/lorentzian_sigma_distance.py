"""Measure nonlocal EP by source distance in a droplet core and its interface."""
import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.lorentzian import CONVENTIONS, LorentzianStepper, Physics, REGIONS, SourceDistanceEP, droplet_masks
from utils.lorentzian_parallel import devices_for, dispatch, member_batches
from scripts.lramb_g_steady import Chunk, tanh_droplet
from scripts.lramb_poisson_range import _device


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for key in Physics.__dataclass_fields__:
        parser.add_argument("--" + key, type=int if key == "n" else float,
                            default=None if key == "radius" else getattr(Physics, key))
    parser.add_argument("--burn-steps", type=int, default=2_000_000)
    parser.add_argument("--production-steps", type=int, default=4096)
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1704)
    parser.add_argument("--smoothing", type=float, default=1., help="mask-only Gaussian smoothing length")
    parser.add_argument("--threshold", type=float, default=0., help="dense-phase threshold after smoothing")
    parser.add_argument("--core-fraction", type=float, default=.4, help="core radius / droplet inradius")
    parser.add_argument("--interface-width", type=float, default=1.5, help="interface half-width in length units")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-gpus", type=int, default=1, help="split the ensemble across visible GPUs")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--lramb-root", type=Path)
    parser.add_argument("--plot-only", "--plot", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] /
                        "results" / "lorentzian_sigma_distance")
    return parser.parse_args()


@torch.inference_mode()
def measure(args):
    if args.radius is None:
        args.radius = args.n * args.dx / 4
    p = Physics(**{key: getattr(args, key) for key in Physics.__dataclass_fields__})
    if (not np.isfinite([args.smoothing, args.interface_width, args.core_fraction, args.threshold]).all()
            or args.smoothing < 0 or args.interface_width < p.dx / 2
            or not 0 < args.core_fraction < 1):
        raise ValueError("Check mask smoothing, interface half-width (>= dx/2), and core fraction")
    if min(args.production_steps, args.members, args.cpu_threads) < 1 or args.burn_steps < 0:
        raise ValueError("Invalid duration, ensemble size or thread count")
    torch.set_num_threads(args.cpu_threads)
    device = _device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    stepper = LorentzianStepper(p, device, args.lramb_root)
    shells = SourceDistanceEP(stepper)
    initial = tanh_droplet(argparse.Namespace(**asdict(p), mean=None))
    phi = torch.as_tensor(initial, device=device).repeat(args.members, 1, 1)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    if args.burn_steps:
        chunk = math.gcd(20, args.burn_steps) if device.type == "cuda" else 1
        burn = Chunk(stepper, phi, rng, chunk, False, device.type == "cuda")
        for done in range(chunk, args.burn_steps + 1, chunk):
            burn.run()
            if done % 10000 == 0 or done == args.burn_steps:
                if bool(burn.bad):
                    raise FloatingPointError("Unstable field during burn-in")
                print(f"burn-in {done}/{args.burn_steps}", flush=True)
        phi = burn.phi
    shape = (args.members, len(CONVENTIONS), len(REGIONS))
    ep = phi.new_zeros((*shape, len(shells.counts)))
    direct = phi.new_zeros(shape)
    max_step_residual = torch.zeros_like(direct)
    site_steps = phi.new_zeros((args.members, len(REGIONS)))
    occupied_steps = torch.zeros_like(site_steps)
    for step in range(1, args.production_steps + 1):
        normal = torch.randn((args.members, 2, p.n, p.n), dtype=phi.dtype, device=device, generator=rng)
        new = stepper(phi, normal)
        mid = (new + phi) / 2
        fields = mid.cpu().numpy()
        if not np.isfinite(fields).all() or np.max(np.abs(fields)) > 30:
            raise FloatingPointError(f"Unstable field at production step {step}")
        mask_np = np.stack([droplet_masks(f, p.dx, args.smoothing, args.threshold,
                                         args.interface_width, args.core_fraction) for f in fields])
        masks = torch.as_tensor(mask_np, device=device)
        by_shell, total = shells.increments(mid, new - phi, masks)
        ep += by_shell
        direct += total
        max_step_residual = torch.maximum(max_step_residual, (by_shell.sum(-1) - total).abs())
        counts = masks.sum((-2, -1))
        site_steps += counts
        occupied_steps += counts > 0
        phi = new
        if step % 1000 == 0:
            print(f"production {step}/{args.production_steps}", flush=True)
    # Check each member, convention and region independently, before averaging.
    torch.testing.assert_close(ep.sum(-1), direct, rtol=2e-10, atol=1e-10)
    cpu = lambda tensor: tensor.cpu().numpy()
    settings = {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}
    settings.update(shell_metric="periodic_chebyshev_cells", device=str(device))
    return dict(settings=json.dumps(settings), ep=cpu(ep), direct_ep=cpu(direct),
                max_step_residual=cpu(max_step_residual), area_time=cpu(site_steps) * p.dx**2 * p.dt,
                occupied_steps=cpu(occupied_steps), shell_radius=shells.radii, offsets_per_shell=shells.counts,
                region_names=REGIONS, conventions=CONVENTIONS,
                final_midpoint=fields[0], final_masks=mask_np[0])


def ensemble(values):
    valid = values[np.isfinite(values).all(axis=-1)]
    empty = np.full(values.shape[1:], np.nan)
    if not len(valid):
        return empty, empty
    return valid.mean(0), valid.std(0, ddof=1) / np.sqrt(len(valid)) if len(valid) > 1 else empty


def render(folder, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cfg = json.loads(str(data["settings"]))
    if "shell_radius" in data:
        centers = data["shell_radius"]
        coordinates = centers[:, None]
        columns = ["R"]
        xlabel = "Chebyshev shell R (lattice cells)"
    else:
        # Previously saved Euclidean spectra retain their original bin labels.
        edges = data["edges"]
        coordinates = np.column_stack((edges[:-1], edges[1:]))
        centers = coordinates.mean(axis=1)
        columns = ["r_low", "r_high"]
        xlabel = "Source separation (periodic Euclidean distance)"
    ep = data["ep"]
    exposure = data["area_time"][:, None, :, None]
    density = np.divide(ep, exposure, out=np.full_like(ep, np.nan), where=exposure > 0)
    duration = cfg["dt"] * cfg["production_steps"]
    with (folder / "sigma_distance.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["convention", "region", *columns, "offsets", "members_with_region",
                         "mean_epr_per_area", "trajectory_sem_per_area", "mean_integrated_epr"])
        for c, convention in enumerate(CONVENTIONS):
            fig, ax = plt.subplots(figsize=(7.5, 4.3))
            for j, region in enumerate(REGIONS):
                mean, sem = ensemble(density[:, c, j])
                integrated = ep[:, c, j].mean(0) / duration
                members = np.count_nonzero(data["area_time"][:, j])
                writer.writerows((convention, region, *coordinates[i], data["offsets_per_shell"][i],
                                  members, mean[i], sem[i], integrated[i]) for i in range(len(mean)))
                if region != "box" and members:
                    ax.errorbar(centers, mean, yerr=sem if members > 1 else None, capsize=2,
                                marker="o", ms=3.5, label=region.capitalize())
            ax.axhline(0, color=".5", lw=.8)
            ax.set(xlabel=xlabel,
                   ylabel="Signed nonlocal EPR / receiving area, per shell",
                   title=f'{convention.capitalize()} midpoint EP     g={cfg["g"]:g}, ell={cfg["ell"]:g}, D={cfg["D"]:g}')
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
            fig.tight_layout()
            fig.savefig(folder / f"sigma_distance_{convention}.png", dpi=170)
            plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
    extent = np.array([0, cfg["n"], 0, cfg["n"]]) * cfg["dx"]
    image = axes[0].imshow(data["final_midpoint"], origin="lower", extent=extent, cmap="RdBu_r")
    fig.colorbar(image, ax=axes[0], shrink=.8)
    axes[0].set_title("Midpoint density")
    regions = data["final_masks"][1].astype(int) + 2 * data["final_masks"][2]
    labels = axes[1].imshow(regions, origin="lower", extent=extent,
                            cmap=ListedColormap(["#f1f1f1", "C0", "C1"]), vmin=-.5, vmax=2.5)
    bar = fig.colorbar(labels, ax=axes[1], ticks=[0, 1, 2], shrink=.8)
    bar.ax.set_yticklabels(["Other", "Core", "Interface"])
    axes[1].set_title("Receiving regions")
    for ax in axes:
        ax.set(xlabel="x", ylabel="y")
    fig.savefig(folder / "droplet_masks.png", dpi=170)
    plt.close(fig)


def _measure_batch(job, device):
    args, members, shard = job
    local = argparse.Namespace(**vars(args))
    local.device, local.members, local.seed = str(device), members, args.seed + shard
    return measure(local)


def measure_parallel(args):
    devices = devices_for(_device(args.device), args.num_gpus)
    if args.members < 1:
        raise ValueError("--members must be positive")
    sizes = member_batches(args.members, len(devices))
    jobs = [(args, size, shard) for shard, size in enumerate(sizes)]
    parts = dispatch(_measure_batch, jobs, devices, args.cpu_threads)
    data = dict(parts[0])
    for key in ("ep", "direct_ep", "area_time", "occupied_steps", "max_step_residual"):
        data[key] = np.concatenate([part[key] for part in parts], axis=0)
    settings = json.loads(data["settings"])
    settings.update(members=args.members, batch_sizes=sizes,
                    devices=devices[:len(sizes)], batch_seeds=[args.seed+i for i in range(len(sizes))])
    data["settings"] = json.dumps(settings)
    return data


def main():
    args = parse_args()
    folder = args.output.resolve()
    path = folder / "sigma_distance.npz"
    if not args.plot_only:
        if path.exists():
            raise FileExistsError(f"Choose a new output or redraw with --plot-only: {path}")
        data = measure_parallel(args)
        folder.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as temp:
            np.savez_compressed(temp, **data)
        Path(temp.name).replace(path)
    with np.load(path) as data:
        render(folder, data)
    print(f"Results: {folder}", flush=True)


if __name__ == "__main__":
    main()
