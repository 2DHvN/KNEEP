"""Command-line settings and per-condition output for Lorentzian experiments."""
import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from models.lorentzian import Physics
from models.lramb_poisson import _atomic_json, _lramb_module
from scripts.lramb_poisson_range import _device
from utils.lorentzian_experiments import fit_condition, simulate
from utils.lorentzian_plots import render, steady_reference

ROOT = Path(__file__).resolve().parents[1]
G_GRID = [-.02, -.01, 0., .01, .02]


def parse_args(mode, argv):
    steady = mode == "steady_g"
    sweep_g = steady or mode == "kneep_g"
    parser = argparse.ArgumentParser(description={
        "steady_g": "Measure Lorentzian steady EPR and time-resolved morphology across g and D.",
        "kneep_single": "Train and test one Lorentzian ShellForce KNEEP model.",
        "kneep_g": "Compare fitted shell contributions to a Lorentzian steady-g reference.",
        "kneep_l": "Compare ensemble mean KNEEP shell spectra across screening lengths.",
    }[mode], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="small CPU/GPU smoke configuration")
    parser.add_argument("--plot-only", action="store_true", help="redraw complete saved results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lramb-root", type=Path, help="defaults to sibling LRAMB repository")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1701, help="simulation seed")
    parser.add_argument("--graph-steps", type=int, default=16, help="CUDA graph chunk, 0 disables")
    parser.add_argument("--g", type=float, nargs="+" if sweep_g else None,
                        default=G_GRID if sweep_g else .01)
    parser.add_argument("--ell", "--l", type=float, nargs="+" if mode == "kneep_l" else None,
                        default=[4., 8., 16.] if mode == "kneep_l" else 8.)
    parser.add_argument("--D", type=float, nargs="+" if steady else None, default=[.05, .1] if steady else .1)
    for key in ("dx", "dt", "a", "b", "kappa", "lam", "mobility"):
        parser.add_argument("--" + key, type=float, default=getattr(Physics, key))
    # Presets are defaults only. Explicit command-line values always win.
    small = argparse.ArgumentParser(add_help=False)
    small.add_argument("--quick", action="store_true")
    quick = small.parse_known_args(argv)[0].quick
    parser.add_argument("--n", type=int, default=8 if quick else 64)
    parser.add_argument("--radius", type=float, help="tanh droplet radius, defaults to n*dx/4")
    parser.add_argument("--burn-steps", type=int, default=8 if quick else 2_000_000)
    parser.add_argument("--production-steps", type=int, default=16 if quick else (100_000 if steady else 2048))
    if steady:
        parser.add_argument("--members", type=int, default=2 if quick else 5)
        parser.add_argument("--diagnostic-every", type=int, default=4 if quick else 1000)
        parser.add_argument("--cluster-threshold", type=float, default=0.)
    else:
        parser.add_argument("--train-members", type=int, default=2 if quick else 8)
        parser.add_argument("--validation-members", type=int, default=1 if quick else 2)
        parser.add_argument("--test-members", type=int, default=2 if quick else 5)
        parser.add_argument("--sample-every", type=int, default=1, help="solver steps per observed transition")
        parser.add_argument("--iterations", type=int, default=4 if quick else 2000)
        parser.add_argument("--batch-size", type=int, default=4 if quick else 32)
        parser.add_argument("--validate-every", type=int, default=2 if quick else 100)
        parser.add_argument("--max-distance", type=int, default=2 if quick else 6)
        parser.add_argument("--width", type=int, default=4 if quick else 32)
        parser.add_argument("--depth", type=int, default=1 if quick else 2)
        parser.add_argument("--fit-seed", type=int, default=17)
    if mode == "kneep_g":
        parser.add_argument("--steady-dir", type=Path, help="completed lorentzian_steady_g output")
    return parser.parse_args(argv)


def default_folder(mode, quick):
    suffix = "_quick" if quick else ""
    return ROOT / "results" / ("lorentzian_" + mode + suffix)


def conditions(args):
    from math import isfinite
    axes = []
    for value in (args.D, args.ell, args.g):
        axis = value if isinstance(value, list) else [value]
        if len(set(axis)) != len(axis):
            raise ValueError("Sweep values must be distinct")
        axes.append(axis)
    if args.burn_steps < 0 or args.graph_steps < 0 or min(args.cpu_threads, args.production_steps) < 1:
        raise ValueError("Invalid burn, production, thread or graph step count")
    if not 0 <= args.seed <= 2**63 - 4:
        raise ValueError("Invalid simulation seed")
    if hasattr(args, "members"):
        if min(args.members, args.diagnostic_every) < 1 or not isfinite(args.cluster_threshold):
            raise ValueError("Invalid ensemble size, diagnostic stride or threshold")
    else:
        if min(args.train_members, args.validation_members, args.test_members, args.iterations,
               args.validate_every, args.batch_size, args.width, args.depth, args.sample_every) < 1:
            raise ValueError("Training and sampling counts must be positive")
        if args.production_steps % args.sample_every or not 2 <= args.max_distance < args.n / 2:
            raise ValueError("sample-every must divide production-steps, and 2 <= max-distance < n/2")
        if not 0 <= args.fit_seed < 2**32:
            raise ValueError("Invalid fit seed")
    base = {k: getattr(args, k) for k in ("n", "dx", "dt", "a", "b", "kappa", "lam", "mobility")}
    radius = args.n * args.dx / 4 if args.radius is None else args.radius
    return [Physics(**base, radius=radius, D=D, ell=ell, g=g) for D, ell, g in product(*axes)]


def main(mode, argv=None):
    args = parse_args(mode, argv)
    folder = (args.output or default_folder(mode, args.quick)).resolve()
    steady_dir = None
    if mode == "kneep_g":
        steady_dir = args.steady_dir
        if args.plot_only and steady_dir is None:
            info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            steady_dir = info["steady_dir"]
        steady_dir = Path(steady_dir or default_folder("steady_g", args.quick)).resolve()
    if not args.plot_only:
        cases = conditions(args)
        params = [asdict(p) for p in cases]
        if steady_dir is not None:
            steady_reference(steady_dir, params, args.burn_steps)
        device = _device(args.device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        torch.set_num_threads(args.cpu_threads)
        args.lramb_root, _ = _lramb_module(args.lramb_root)
        ignored = {"output", "plot_only", "lramb_root", "device", "steady_dir", "quick"}
        info = dict(mode=mode, conditions=params,
                    settings={k: v for k, v in vars(args).items() if k not in ignored},
                    device=str(device), lramb_root=str(args.lramb_root),
                    steady_dir=str(steady_dir) if steady_dir else None)
        folder.mkdir(parents=True, exist_ok=True)
        manifest = folder / "run.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != info:
                raise ValueError(f"Output configuration differs. Choose a new --output: {folder}")
        else:
            _atomic_json(info, manifest)
        for i, p in enumerate(cases):
            destination = folder / f"case_{i:03d}"
            print(f"[{i+1}/{len(cases)}] g={p.g:g}, ell={p.ell:g}, D={p.D:g}", flush=True)
            if destination.is_dir():
                continue
            with TemporaryDirectory(dir=folder) as temporary:
                pending = Path(temporary) / "case"
                pending.mkdir()
                if mode == "steady_g":
                    import numpy as np
                    _, data = simulate(p, args, device, args.members, args.seed + 3, diagnostics=True)
                    np.savez(pending / "observables.npz", **data)
                else:
                    fit_condition(pending, p, args, device)
                pending.rename(destination)
    render(folder, mode, steady_dir)
    print(f"Results: {folder}", flush=True)
