"""Stream one Lorentzian density trajectory to an H.264 MP4."""
import argparse
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from models.lorentzian import LorentzianStepper, Physics
from scripts.lramb_g_steady import Chunk, tanh_droplet
from scripts.lramb_poisson_range import _device


def encoder():
    # Some Python environments ship a CLI named ffmpeg that is not the encoder.
    path = matplotlib.rcParams["animation.ffmpeg_path"]
    try:
        probe = subprocess.run([path, "-version"], capture_output=True, timeout=10)
        if probe.returncode == 0 and b"ffmpeg version" in probe.stdout:
            return path
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise RuntimeError("Install FFmpeg with an H.264 encoder in the KNEEP environment") from error


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in Physics.__dataclass_fields__:
        parser.add_argument("--"+key, *(["--l"] if key == "ell" else []),
                            type=int if key == "n" else float,
                            default=None if key == "radius" else getattr(Physics, key))
    parser.add_argument("--steps", type=int, default=10000, help="total steps from the initial droplet")
    parser.add_argument("--frame-every", type=int, default=50, help="steps per movie frame")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1704)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--lramb-root", type=Path)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--output", type=Path, help="output MP4 path")
    args = parser.parse_args()
    if min(args.steps, args.frame_every, args.fps, args.cpu_threads) < 1:
        parser.error("steps, frame-every, fps and cpu-threads must be positive")
    args.radius = args.n*args.dx/4 if args.radius is None else args.radius
    p = Physics(**{key: getattr(args, key) for key in Physics.__dataclass_fields__})
    out = args.output or ROOT/"results"/"lorentzian_video"/f"g{p.g}_ell{p.ell}_D{p.D}_seed{args.seed}.mp4"
    if out.suffix.lower() != ".mp4" or out.exists():
        parser.error(f"Choose an unused .mp4 output path: {out}")
    total_frames = 1 + (args.steps + args.frame_every - 1) // args.frame_every
    print(f"Preparing {out.resolve()} ({args.steps:,} steps, {total_frames:,} frames)", flush=True)
    matplotlib.rcParams["animation.ffmpeg_path"] = encoder()
    target = _device(args.device)
    torch.set_num_threads(args.cpu_threads)
    stepper = LorentzianStepper(p, target, args.lramb_root)
    initial = tanh_droplet(argparse.Namespace(**asdict(p), mean=None))
    phi = torch.as_tensor(initial, device=target)[None]
    rng = torch.Generator(device=target).manual_seed(args.seed)
    runner = Chunk(stepper, phi, rng, 1, False, False)
    fig, ax = plt.subplots(figsize=(5.6, 5.2), layout="constrained")
    limit = 1.5 * np.sqrt(-p.a/p.b)
    extent = [0, p.n*p.dx, 0, p.n*p.dx]
    im = ax.imshow(initial, origin="lower", extent=extent, interpolation="nearest",
                   cmap="RdBu_r", vmin=-limit, vmax=limit)
    fig.colorbar(im, ax=ax, label="Density field")
    ax.set(xlabel="x", ylabel="y")
    writer = FFMpegWriter(fps=args.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        movie = Path(tmp)/"density.mp4"
        with writer.saving(fig, str(movie), dpi=100):
            frames = 0
            report_at = time.monotonic() + 30
            for step in range(args.steps + 1):
                if step:
                    runner.run()
                if step % args.frame_every == 0 or step == args.steps:
                    if bool(runner.bad):
                        raise FloatingPointError(f"Unstable field before frame at step {step}")
                    im.set_data(runner.phi[0].cpu().numpy())
                    ax.set_title(f"g={p.g:g}     ell={p.ell:g}     D={p.D:g}     t={step*p.dt:g}")
                    writer.grab_frame()
                    frames += 1
                now = time.monotonic()
                if step in (0, args.steps) or now >= report_at:
                    print(f"Step {step:,}/{args.steps:,} ({100*step/args.steps:.1f}%) | "
                          f"frames {frames:,}/{total_frames:,}", flush=True)
                    report_at = now + 30
            print("Finalizing MP4...", flush=True)
        movie.rename(out)
    plt.close(fig)
    print(out.resolve(), flush=True)


if __name__ == "__main__":
    main()
