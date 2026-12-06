"""Compare endpoint-midpoint active EP after subsampling one fine-dt path.

This tests observation-interval sensitivity, not integrator dt convergence.
No fitting. All sampling strides use the same production time window.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.lramb_poisson import _lramb_module
from scripts.lramb_g_steady import Chunk, step_count, tanh_droplet


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sampling-intervals', '--strides', nargs='+', type=int,
                   default=[1, 2, 4, 8, 16, 32, 64], help='positive integer multiples of dt; baseline 1 is always included')
    p.add_argument('--g', nargs='+', type=float, default=[0.])
    p.add_argument('--trajectories', type=int, default=5)
    p.add_argument('--burn-time', type=float, default=20000.)
    p.add_argument('--production-time', type=float, default=1000.)
    p.add_argument('--average-steps', nargs='+', type=int,
                   help='production-prefix lengths in solver steps; rounded UP to lcm(strides), final length always included')
    p.add_argument('--dt', type=float, default=.01)
    p.add_argument('--n', type=int, default=64)
    for key, value in dict(dx=1., a=-.25, b=.25, kappa=1., lam=1., zeta=0.,
                           mobility=1., D=.1, ell=2.).items():
        p.add_argument('--'+key, type=float, default=value)
    p.add_argument('--initial', choices=['tanh', 'random', 'stripe'], default='tanh')
    p.add_argument('--radius', type=float, default=16.)
    p.add_argument('--mean', type=float, help='random/stripe only; default -0.2')
    p.add_argument('--seed', type=int, default=1701)
    p.add_argument('--device', default='auto')
    p.add_argument('--cpu-threads', type=int, default=1)
    p.add_argument('--graph-steps', type=int, default=20, help='CUDA burn-in graph chunk; 0 disables')
    p.add_argument('--diagnostic-every', type=int, default=1000)
    p.add_argument('--lramb-root', type=Path)
    p.add_argument('--output', type=Path, default=ROOT/'results'/'sampling_epr')
    p.add_argument('--plot-only', action='store_true')
    return p.parse_args(argv)


def common_window(steps, strides):
    if not strides or any(s < 1 for s in strides):
        raise ValueError('sampling intervals must be positive integers')
    strides = sorted(set([1, *strides]))
    common = math.lcm(*strides)
    used = steps//common*common
    if used == 0:
        raise ValueError(f'production requires at least lcm(strides)={common} steps for a common time window')
    return strides, used


class EndpointEP:
    """Streaming endpoints; never substitute a sum of fine-step EP for coarse EP."""
    def __init__(self, stepper, phi, strides):
        self.stepper, self.strides = stepper, strides
        self.endpoints = [phi.clone() for _ in strides]
        self.total = torch.zeros((len(strides), len(phi)), device=phi.device, dtype=torch.float64)

    def observe(self, step, phi):
        for i, stride in enumerate(self.strides):
            if step % stride == 0:
                old = self.endpoints[i]
                mu = self.stepper.effective_active((old+phi)/2)
                self.total[i].add_((-mu*(phi-old)).sum((-2, -1))
                                   * self.stepper.dx**2/self.stepper.D)
                old.copy_(phi)


def averaging_steps(used, strides, requested=None):
    unit = math.lcm(*strides)
    if requested is None:
        return np.unique(np.rint(np.geomspace(1, used//unit, min(40, used//unit))).astype(np.int64))*unit
    if not requested or any(s < 1 or s > used for s in requested):
        raise ValueError('--average-steps must lie between 1 and the used production steps')
    return np.array(sorted({used, *((s+unit-1)//unit*unit for s in requested)}), dtype=np.int64)


def prefix_statistics(ep, steps, dt):
    """ep shape: prefix, stride, g, independent trajectory."""
    rates = ep/(np.asarray(steps)*dt)[:, None, None, None]
    mean = rates.mean(-1)
    sem = rates.std(-1, ddof=1)/np.sqrt(rates.shape[-1]) if rates.shape[-1] > 1 else np.full_like(mean, np.nan)
    relative = np.full_like(mean, np.nan)
    np.divide(sem, np.abs(mean), out=relative, where=np.abs(mean)>1e-12)
    return rates, mean, sem, relative


@torch.inference_mode()
def simulate(args):
    if not math.isfinite(args.dt) or args.dt <= 0:
        raise ValueError('dt must be finite and positive')
    burn = step_count(args.burn_time, args.dt)
    requested = step_count(args.production_time, args.dt)
    strides, used = common_window(requested, args.sampling_intervals)
    prefixes = averaging_steps(used, strides, args.average_steps)
    if min(args.trajectories, args.cpu_threads, args.diagnostic_every) < 1 or args.graph_steps < 0 or args.seed < 0:
        raise ValueError('Invalid trajectory/thread/diagnostic/graph/seed setting')
    if not np.isfinite(args.g).all() or len(set(args.g)) != len(args.g):
        raise ValueError('g must contain distinct finite values')
    if (args.output/'config.json').exists():
        raise FileExistsError('Use a fresh --output, or --plot-only for saved results')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    torch.set_num_threads(args.cpu_threads)
    root, lramb = _lramb_module(args.lramb_root)
    from lramb.torch_stencils import from_model
    droplet = tanh_droplet(args) if args.initial == 'tanh' else None
    mean = float(droplet.mean()) if droplet is not None else (-.2 if args.mean is None else args.mean)
    parameters = lramb.Parameters(**{k:getattr(args, k) for k in
        ('n', 'dx', 'dt', 'a', 'b', 'kappa', 'lam', 'zeta', 'mobility', 'D')}, mean=mean, seed=args.seed)
    model = lramb.ActiveModelB(parameters, lramb.KernelSpec('poisson', strength=1., ell=args.ell))
    stepper = from_model(model, device, torch.float64)
    couplings = torch.tensor(args.g, device=device, dtype=torch.float64).repeat_interleave(args.trajectories)
    stepper.kernel = stepper.kernel[None]*couplings[:, None, None]
    fields = []
    for i in range(len(couplings)):
        model.rng = np.random.default_rng(args.seed+i)
        fields.append(droplet if droplet is not None else model.initial_field(args.initial))
    phi = torch.tensor(np.stack(fields), device=device, dtype=torch.float64)
    initial_mean = phi.mean((-2, -1)).clone()
    rng = torch.Generator(device=device).manual_seed(args.seed)
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    config.update(device=str(device), lramb_root=str(root), resolved_mean=mean,
        strides=strides, burn_steps=burn, requested_production_steps=requested,
        used_production_steps=used, discarded_tail_steps=requested-used, duration=used*args.dt,
        ep_definition='-dx^2/D * sum(mu_active_eff((phi_start+phi_end)/2)*(phi_end-phi_start))',
        comparison='same trajectories, same common time window; k=1 is a discrete-dt reference, not exact truth',
        average_steps_resolved=prefixes.tolist(),
        averaging_uncertainty='SEM across independent trajectory prefix means; nested prefixes are correlated; not error versus truth',
        complete=False)
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output/'config.json'
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(f'Batch={len(phi)}; burn={burn:,}; production={used:,} steps; strides={strides}', flush=True)
    if used != requested:
        print(f'Common window: omitted {requested-used} tail steps for ALL strides; duration={used*args.dt:g}', flush=True)
    times, variances = [], []
    def diagnostic(step):
        if not bool(torch.isfinite(phi).all()) or float(phi.abs().max()) > 30:
            raise FloatingPointError('Unstable field; reduce dt')
        times.append(step*args.dt)
        variances.append(phi.var((-2, -1), correction=0).cpu().numpy())
    diagnostic(0)
    started = time.perf_counter()
    capture = device.type == 'cuda' and args.graph_steps > 0
    chunk = math.gcd(args.graph_steps, math.gcd(burn, args.diagnostic_every)) if capture else 1
    runner = Chunk(stepper, phi, rng, chunk, False, capture) if burn else None
    report = time.perf_counter()+30
    for done in range(chunk, burn+1, chunk):
        runner.run()
        phi = runner.phi
        if done % args.diagnostic_every == 0 or done == burn:
            if bool(runner.bad):
                raise FloatingPointError('Unstable burn-in')
            diagnostic(done)
        if time.perf_counter() >= report:
            print(f'burn {done:,}/{burn:,}', flush=True); report = time.perf_counter()+30
    # Streaming production needs only one retained endpoint per stride.
    accumulator = EndpointEP(stepper, phi, strides)
    prefix_ep = []
    prefix_index = 0
    for done in range(1, used+1):
        normal = torch.randn((len(phi), 2, args.n, args.n), dtype=phi.dtype, device=device, generator=rng)
        phi = stepper(phi, normal)
        accumulator.observe(done, phi)
        if done == prefixes[prefix_index]:
            prefix_ep.append(accumulator.total.cpu().numpy().copy())
            prefix_index += 1
        if done % args.diagnostic_every == 0 or done == used:
            diagnostic(burn+done)
        if time.perf_counter() >= report:
            print(f'production {done:,}/{used:,}', flush=True); report = time.perf_counter()+30
    total = accumulator.total.cpu().numpy().reshape(len(strides), len(args.g), args.trajectories)
    mass_error = (phi.mean((-2, -1))-initial_mean).cpu().numpy()
    if not np.isfinite(total).all():
        raise FloatingPointError('Nonfinite entropy accumulation')
    np.savez(args.output/'sampling_epr.npz', strides=strides, sampling_dt=np.array(strides)*args.dt,
        total_ep=total, epr=total/(used*args.dt), time=times, field_variance=np.stack(variances),
        average_steps=prefixes,
        prefix_total_ep=np.stack(prefix_ep).reshape(len(prefixes), len(strides), len(args.g), args.trajectories),
        mass_error=mass_error, final_fields=phi.cpu().numpy())
    config.update(complete=True, elapsed_seconds=time.perf_counter()-started)
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')


def render(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg = json.loads((folder/'config.json').read_text(encoding='utf-8'))
    if not cfg['complete']:
        raise ValueError('Simulation is incomplete')
    with np.load(folder/'sampling_epr.npz') as data:
        rates, total, strides, delta = (data[k] for k in ('epr', 'total_ep', 'strides', 'sampling_dt'))
        means = rates.mean(-1)
        sem = rates.std(-1, ddof=1)/np.sqrt(rates.shape[-1]) if rates.shape[-1] > 1 else np.full_like(means, np.nan)
        difference = rates-rates[0:1]  # paired path comparison
        diff_sem = difference.std(-1, ddof=1)/np.sqrt(rates.shape[-1]) if rates.shape[-1] > 1 else np.full_like(means, np.nan)
        ratio = np.full_like(means, np.nan)
        np.divide(means, means[0:1], out=ratio, where=np.abs(means[0:1]) > 1e-12)
        for name, values, errors, ylabel in (
            ('epr_vs_sampling', means, sem, 'Time-averaged total active EPR'),
            ('epr_difference_vs_sampling', difference.mean(-1), diff_sem, 'EPR(k dt) - EPR(dt), paired trajectories'),
            ('epr_ratio_vs_sampling', ratio, None, 'Mean EPR(k dt) / mean EPR(dt)')):
            fig, ax = plt.subplots()
            for gi, g in enumerate(cfg['g']):
                ax.errorbar(delta, values[:, gi], yerr=errors[:, gi] if errors is not None and rates.shape[-1]>1 else None,
                            fmt='o-', label=f'g={g:g}')
            ax.set_xscale('log', base=2)
            ax.set(xlabel='Observation interval k dt', ylabel=ylabel)
            ax.legend(); fig.tight_layout(); fig.savefig(folder/(name+'.png'), dpi=170); plt.close(fig)
        fig, axes = plt.subplots(len(cfg['g']), 1, figsize=(8, 3*len(cfg['g'])), squeeze=False)
        for gi, g in enumerate(cfg['g']):
            start = gi*cfg['trajectories']
            axes[gi, 0].plot(data['time'], data['field_variance'][:, start:start+cfg['trajectories']])
            axes[gi, 0].axvline(cfg['burn_time'], color='k', ls='--')
            axes[gi, 0].set(xlabel='Time', ylabel='Spatial field variance', title=f'g={g:g}')
        fig.tight_layout(); fig.savefig(folder/'field_fluctuation.png', dpi=150); plt.close(fig)
        with (folder/'sampling_summary.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['g','stride','sampling_dt','duration','intervals','mean_total_ep','mean_epr','trajectory_sem',
                             'paired_difference','paired_difference_sem','ratio_to_dt'])
            for gi, g in enumerate(cfg['g']):
                for i, stride in enumerate(strides):
                    writer.writerow([g, stride, delta[i], cfg['duration'], cfg['used_production_steps']//stride,
                        total[i, gi].mean(), means[i, gi], sem[i, gi], difference[i, gi].mean(), diff_sem[i, gi], ratio[i, gi]])
        if 'prefix_total_ep' in data:
            render_averaging(folder, cfg, data)
        else:
            print('Averaging-length plots unavailable: this old file contains only final EP totals. Run a new simulation to record prefixes.', flush=True)
    print(f'Results: {folder}', flush=True)


def render_averaging(folder, cfg, data):
    import matplotlib.pyplot as plt
    steps = data['average_steps']
    duration = steps*cfg['dt']
    rates, means, sem, relative = prefix_statistics(data['prefix_total_ep'], steps, cfg['dt'])
    rows = []
    for gi, g in enumerate(cfg['g']):
        destination = folder/f'g_{g:g}'
        destination.mkdir(exist_ok=True)
        plots = [('running_epr', means, 'Prefix time-averaged EPR', True),
                 ('epr_sem_vs_duration', sem, 'SEM of ensemble mean EPR', False),
                 ('epr_relative_sem_vs_duration', relative, 'SEM / |ensemble mean EPR|', False),
                 ('epr_drift_vs_duration', means-means[-1:], 'Prefix mean minus full-window mean (not true error)', False)]
        for name, values, ylabel, errorbars in plots:
            fig, ax = plt.subplots(figsize=(8, 4.8))
            for si, stride in enumerate(data['strides']):
                line, = ax.plot(duration, values[:, si, gi], 'o-', ms=3, label=f'k={stride}')
                if errorbars and rates.shape[-1]>1:
                    ax.fill_between(duration, means[:, si, gi]-sem[:, si, gi],
                                    means[:, si, gi]+sem[:, si, gi], color=line.get_color(), alpha=.15)
            ax.set_xscale('log')
            ax.set(xlabel='Averaging duration T after burn-in', ylabel=ylabel, title=f'g={g:g}')
            top = ax.secondary_xaxis('top', functions=(lambda t:t/cfg['dt'], lambda n:n*cfg['dt']))
            top.set_xlabel('Production solver steps')
            ax.legend(ncol=2)
            if rates.shape[-1] == 1:
                ax.text(.02, .02, 'One trajectory: SEM unavailable', transform=ax.transAxes)
            fig.tight_layout(); fig.savefig(destination/(name+'.png'), dpi=170); plt.close(fig)
        # Individual baseline paths reveal replica-to-replica scatter directly.
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.plot(duration, rates[:, 0, gi], alpha=.5)
        ax.plot(duration, means[:, 0, gi], 'k-', lw=2, label='Ensemble mean')
        ax.set(xscale='log', xlabel='Averaging duration T after burn-in', ylabel='EPR, k=1', title=f'g={g:g}: individual trajectories')
        ax.legend(); fig.tight_layout(); fig.savefig(destination/'running_epr_trajectories.png', dpi=170); plt.close(fig)
        for ti, step in enumerate(steps):
            for si, stride in enumerate(data['strides']):
                rows.append([g, stride, step, duration[ti], step//stride,
                    means[ti, si, gi], sem[ti, si, gi], relative[ti, si, gi],
                    means[ti, si, gi]-means[-1, si, gi]])
    with (folder/'averaging_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['g','stride','production_steps','averaging_time','sample_intervals',
                         'mean_epr','trajectory_sem','relative_sem','difference_from_full_window'])
        writer.writerows(rows)


if __name__ == '__main__':
    args = parse_args()
    if not args.plot_only:
        simulate(args)
    render(args.output)
