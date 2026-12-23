"""Refit independent KNEEP seeds on the retained Lorentzian g sweep."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from models.lorentzian import Physics
from utils.lorentzian_experiments import fit_condition
from utils.lorentzian_parallel import devices_for, dispatch

GRID = tuple(i / 1000 for i in range(8))
SEEDS = (3, 4, 5, 6, 7)
SPLITS = ("train", "validation", "test")


def read_scores(folder, settings):
    with np.load(folder / "observables.npz") as data:
        scores, active = data["shell_epr"], data["reference_epr"]
        if data["iterations"][-1] != settings["iterations"]:
            raise ValueError(f"Incomplete training: {folder}")
    if (scores.shape != (settings["test_members"], settings["max_distance"] + 1)
            or active.shape != (len(scores),)
            or not np.isfinite(scores).all() or not np.isfinite(active).all()):
        raise ValueError(f"Invalid scores: {folder}")
    return scores, active


def inspect_case(source, g):
    meta = json.loads((source / "data.json").read_text())
    p, settings = Physics(**meta["physics"]), meta["settings"]
    if (meta["format"] != "lorentzian-retained-v1" or p.g != g
            or (p.lam, p.ell, p.D) != (-1, 8, .01)
            or (settings["seed"], settings["fit_seed"]) != (3, 3)):
        raise ValueError(f"Unexpected source settings: {source}")
    scores, active = read_scores(source, settings)
    for split in SPLITS:
        path = source / f"{split}_trajectory.pt"
        if path.stat().st_size < 4 * np.prod(shape(p, settings, split)):
            raise ValueError(f"Truncated trajectory: {path}")
    return p, settings, scores, active


def shape(p, settings, split):
    return (settings[split + "_members"], settings[split + "_steps"] //
            settings["sample_every"] + 1, 1, p.n, p.n)


def refit(job, device):
    source, dest, g = job
    p, settings, baseline, active = inspect_case(source, g)
    scores = [baseline]
    videos = []
    for seed in SEEDS[1:]:
        folder = dest / f"seed_{seed}"
        label = f"[{device}] g={g:.3f} seed={seed}"
        if not folder.exists():
            if not videos:
                print(f"{label} loading shared CPU trajectories", flush=True)
                for split in SPLITS:
                    video = torch.load(source / f"{split}_trajectory.pt",
                                       map_location="cpu", weights_only=True)
                    if video.shape != shape(p, settings, split) or video.dtype != torch.float32:
                        raise ValueError(f"Unexpected {split} tensor in {source}")
                    videos.append(video)
            pending = dest / f"seed_{seed}.partial"
            pending.mkdir(parents=True, exist_ok=True)
            args = argparse.Namespace(**{**settings, "fit_seed": seed, "output": str(folder),
                                         "device": str(device), "num_gpus": 1})
            start = time.monotonic()
            print(f"{label} training -> {pending}", flush=True)
            fit_condition(pending, p, args, device, videos=videos, reference=active)
            read_scores(pending, settings)
            pending.rename(folder)
            print(f"{label} complete in {(time.monotonic()-start)/3600:.2f} h", flush=True)
        else:
            print(f"{label} reusing completed fit", flush=True)
        result, reference = read_scores(folder, settings)
        np.testing.assert_array_equal(reference, active)
        scores.append(result)
    return np.stack(scores), active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results/kneep_lam-1")
    parser.add_argument("--output", type=Path, default=ROOT / "results/kneep_lam-1_seeds")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="Only check metadata and file sizes")
    args = parser.parse_args()
    src, out = args.source.resolve(), args.output.resolve()
    if src == out or src in out.parents or out in src.parents:
        parser.error("Use separate source and output trees")
    jobs = []
    manifest = dict(source=str(src), seeds=list(SEEDS), cases=[])
    for i, g in enumerate(GRID):
        name = f"case_{i:03d}"
        source = src / name
        p, settings, _, _ = inspect_case(source, g)
        if i and (settings != previous or vars(p) != {**physics, "g": g}):
            raise ValueError(f"Inconsistent parameters: {source}")
        previous, physics = settings, vars(p)
        jobs.append((source, out / name, g))
        manifest["cases"].append(dict(physics=physics, settings=settings,
                                      data_mtime=[f.stat().st_mtime_ns for f in
                                                  [source / "observables.npz",
                                                   *sorted(source.glob("*_trajectory.pt"))]]))
    print(f"Checked {len(jobs)} cases. Reuse fit 3, train {SEEDS[1:]}.", flush=True)
    path = out / "run.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        parser.error("Output belongs to different inputs. Choose a fresh --output.")
    if args.check:
        return
    devices = devices_for(torch.device(args.device), args.num_gpus)
    out.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("x") as f:
            json.dump(manifest, f, indent=2)
    results = dispatch(refit, jobs, devices, settings["cpu_threads"])
    raw = np.stack([r[0] for r in results]).astype(np.float64)
    per_seed = raw.mean(axis=2)
    np.savez(out / "summary.npz", g=GRID, fit_seeds=SEEDS,
             shell_epr=raw, active_epr=np.stack([r[1] for r in results]),
             seed_mean=per_seed.mean(axis=1),
             seed_sem=per_seed.std(axis=1, ddof=1) / np.sqrt(len(SEEDS)),
             trajectory_sem=raw.std(axis=2, ddof=1) / np.sqrt(raw.shape[2]))
    print(f"Complete: {out / 'summary.npz'}", flush=True)


if __name__ == "__main__":
    main()
