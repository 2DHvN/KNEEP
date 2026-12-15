"""Simulation and held-out KNEEP evaluation shared by the Lorentzian scripts."""
from argparse import Namespace
from dataclasses import asdict
import math
import json

import numpy as np
import torch
from tqdm.auto import tqdm

from models.lorentzian import LorentzianStepper
from scripts.lramb_g_steady import Chunk, cluster_area, tanh_droplet
from utils.training import TrainingConfig, predict_epr_branch_increments, train_model


@torch.inference_mode()
def simulate(p, args, device, members, seed, *, diagnostics=False, video=False, measure_ep=True, initial_field=None, burn_only=False, label="simulation"):
    stepper = LorentzianStepper(p, device, args.lramb_root)
    # tanh_droplet expects the optional mean-shift argument used by the older CLI.
    initial = tanh_droplet(Namespace(**asdict(p), mean=None))
    phi = (torch.as_tensor(initial, device=device).repeat(members, 1, 1)
           if initial_field is None else initial_field.to(device).clone())
    rng = torch.Generator(device=device).manual_seed(seed)
    times, variance, areas = [], [], []
    active_blocks = []
    frames = None
    if video:
        frames = torch.empty((members, args.production_steps // args.sample_every + 1,
                              1, p.n, p.n), dtype=torch.float32, device="cpu")

    def observe(step, field):
        fields = field.cpu().numpy()
        times.append(p.dt * step)
        variance.append(fields.var(axis=(-2, -1)))
        areas.append([cluster_area(f, args.cluster_threshold, p.dx) for f in fields])

    if diagnostics:
        observe(0, phi)
    for production, steps in ((False, args.burn_steps), (True, args.production_steps)):
        if production and burn_only:
            return phi.clone()
        if production and video:
            frames[:, 0, 0].copy_(phi)
        if steps == 0:
            continue
        # Each graph ends exactly on observations and phase boundaries.
        chunk = math.gcd(steps, args.graph_steps) if device.type == "cuda" and args.graph_steps else 1
        if diagnostics:
            chunk = math.gcd(chunk, args.diagnostic_every)
        if production and video:
            chunk = math.gcd(chunk, args.sample_every)
        runner = Chunk(stepper, phi, rng, chunk, production and measure_ep,
                       device.type == "cuda" and args.graph_steps > 0)
        phase = "production" if production else "burn-in"
        description = f"[{device}] g={p.g:g} ell={p.ell:g} D={p.D:g} {label} {phase}"
        with tqdm(total=steps, desc=description, unit="step", mininterval=1., dynamic_ncols=True) as bar:
            previous_ep = runner.ep.clone()
            for done in range(chunk, steps + 1, chunk):
                runner.run()
                if diagnostics and (done % args.diagnostic_every == 0 or done == steps):
                    observe(done + (args.burn_steps if production else 0), runner.phi)
                if production and video and done % args.sample_every == 0:
                    frames[:, done // args.sample_every, 0].copy_(runner.phi)
                    if measure_ep:
                        active_blocks.append((runner.ep - previous_ep).cpu().numpy().copy())
                        previous_ep.copy_(runner.ep)
                if done % 10000 == 0 or done == steps:
                    if bool(runner.bad):
                        raise FloatingPointError(f"Unstable field at step {done}, g={p.g}, D={p.D}, ell={p.ell}")
                bar.update(chunk)
        phi = runner.phi
    rate = runner.ep.cpu().numpy() / (args.production_steps * p.dt)
    if not np.isfinite(rate).all():
        raise FloatingPointError("Nonfinite midpoint EPR")
    return frames, dict(reference_epr=rate, active_ep_increments=np.asarray(active_blocks).T, time=np.asarray(times),
                        spatial_variance=np.asarray(variance), cluster_area=np.asarray(areas))


def fit_condition(folder, p, args, device, *, videos=None, reference=None, device_ids=None, live_folder=None):
    if videos is None:
        videos = []
        counts = (args.train_members, args.validation_members, args.test_members)
        burned = simulate(p, args, device, sum(counts), args.seed, burn_only=True, label="joint train+validation+test")
        torch.save(burned.cpu(), folder / "burned_fields.pt")
        offset = 0
        for split, (members, steps) in enumerate(zip(counts, (args.train_steps, args.validation_steps, args.test_steps))):
            split_args = Namespace(**{**vars(args), "burn_steps": 0, "production_steps": steps})
            frames, measurements = simulate(p, split_args, device, members, args.seed + split + 1,
                                            video=True, measure_ep=(split == 2),
                                            initial_field=burned[offset:offset + members],
                                            label=("train", "validation", "test")[split])
            split_name = ("train", "validation", "test")[split]
            torch.save(frames, folder / f"{split_name}_trajectory.pt")
            np.savez(folder / f"{split_name}_diagnostics.npz",
                     spatial_variance=frames[:, :, 0].var(dim=(-2, -1), correction=0).numpy(),
                     time=np.arange(frames.shape[1]) * p.dt * args.sample_every)
            if split == 2:
                np.savez(folder / "active_evaluation.npz",
                         active_ep_increments=measurements["active_ep_increments"],
                         active_epr=measurements["reference_epr"],
                         interval_dt=p.dt * args.sample_every)
            videos.append(frames)
            offset += members
        del burned
        reference = measurements["reference_epr"]
    train, validation, test = videos
    metadata = dict(format="lorentzian-retained-v1", physics=asdict(p),
                    settings={k: str(v) if hasattr(v, '__fspath__') else v for k, v in vars(args).items()},
                    trajectory_axes=["member", "frame", "channel", "y", "x"],
                    frame_dt=p.dt * args.sample_every,
                    reference="active midpoint EPR at every solver step; full production average",
                    predicted="branch entropy increments at saved-frame intervals")
    (folder / "data.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    config = TrainingConfig(iterations=args.iterations, validate_every=min(args.iterations, args.validate_every),
                            train_batch_size=args.batch_size, train_micro_batch_size=args.microbatch,
                            validation_batch_size=args.evaluation_batch,
                            prediction_batch_size=args.evaluation_batch,
                            learning_rate=args.lr, lr_min=args.min_lr, lr_scheduler=args.scheduler,
                            weight_decay=args.weight_decay, alpha=args.alpha, gradient_clip=args.clip_norm)
    live_folder = folder if live_folder is None else live_folder
    live_folder.mkdir(parents=True, exist_ok=True)
    print(f"Live loss plot: {live_folder / 'training_loss.png'}", flush=True)

    def update_history(history):
        # Use Agg directly: works in Slurm workers without a display server.
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig = Figure(figsize=(10, 4))
        FigureCanvasAgg(fig)
        loss_ax, lr_ax = fig.subplots(1, 2)
        loss_ax.plot(history['iteration'], history['train'], label='Train')
        loss_ax.plot(history['iteration'], history['validation'], label='Validation')
        loss_ax.set(xlabel='Optimizer update', ylabel='Loss', title=f'g={p.g:g}, ell={p.ell:g}')
        loss_ax.legend()
        lr_ax.plot(history['iteration'], history['lr'])
        lr_ax.set(xlabel='Optimizer update', ylabel='Learning rate', yscale='log')
        fig.tight_layout()
        for target in set((folder, live_folder)):
            temporary = target / 'training_loss.tmp.png'
            fig.savefig(temporary, dpi=150)
            temporary.replace(target / 'training_loss.png')
            temporary = target / 'history.tmp.json'
            temporary.write_text(json.dumps(history, indent=2), encoding='utf-8')
            temporary.replace(target / 'history.json')

    def save_last(state):
        temporary = folder / "last.tmp.pt"
        torch.save(state, temporary)
        temporary.replace(folder / "last.pt")

    result = train_model(train, validation, config, model_seed=args.fit_seed, device=device,
                         n_components=1, max_distance=args.max_distance, hidden_channels=args.width,
                         hidden_layers=args.depth, device_ids=device_ids, history_callback=update_history, checkpoint_callback=save_last)
    if not math.isfinite(result.best_validation_loss):
        raise FloatingPointError("Nonfinite validation loss")
    scores = predict_epr_branch_increments(result, test, config.prediction_batch_size, device)
    scores = scores.reshape(args.test_members, test.shape[1] - 1, args.max_distance + 1)
    # The existing global KNEEP score is an entropy increment, already spatially reduced.
    shells = scores.mean(axis=1, dtype=np.float64) / (p.dt * args.sample_every)
    if not np.isfinite(shells).all():
        raise FloatingPointError("Nonfinite held-out shell EPR")
    torch.save(dict(model_state=result.model.state_dict(), mean=result.mean, std=result.std,
                    best_iteration=result.best_iteration, training=asdict(config),
                    model=dict(n_components=1, max_distance=args.max_distance,
                               hidden_channels=args.width, hidden_layers=args.depth)),
               folder / "best.pt")
    np.savez(folder / "evaluation.npz", branch_ep_increments=scores,
             predicted_epr=shells.sum(axis=1), branch_epr=shells,
             active_epr=reference, frame_dt=p.dt * args.sample_every,
             time=np.arange(1, test.shape[1]) * p.dt * args.sample_every)
    np.savez(folder / "observables.npz", shell_epr=shells,
             reference_epr=reference, iterations=result.history_iterations,
             train_loss=result.train_losses, validation_loss=result.validation_losses)

    from utils.lorentzian_reference import compute_reference, render_reference
    compute_reference(folder, device=device, batch_size=min(args.evaluation_batch, 32),
                      lramb_root=args.lramb_root)
    render_reference(folder)
