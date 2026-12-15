"""Source-distance reference from retained test fields (no new simulation)."""
import json
from pathlib import Path
import numpy as np
import torch
from tqdm.auto import tqdm
from models.lorentzian import Physics, LorentzianStepper, SourceDistanceEP


@torch.inference_mode()
@torch.backends.cudnn.flags(enabled=False)
def compute_reference(folder, device="cpu", batch_size=32, lramb_root=None):
    folder = Path(folder)
    metadata = json.loads((folder / "data.json").read_text(encoding="utf-8"))
    p = Physics(**metadata["physics"])
    video = torch.load(folder / "test_trajectory.pt", mmap=True, weights_only=True)
    spacing = metadata["frame_dt"]
    stepper = LorentzianStepper(p, device, lramb_root)
    decomposition = SourceDistanceEP(stepper)
    members, frames = video.shape[:2]
    intervals = frames - 1
    nonlocal_ep = np.zeros((members, len(decomposition.radii)), dtype=np.float64)
    local_ep = np.zeros(members)
    direct_ep = np.zeros(members)
    residual = 0.
    for member in range(members):
        for start in tqdm(range(0, intervals, batch_size), desc=f"Source-distance member {member}"):
            stop = min(start + batch_size, intervals)
            old = video[member, start:stop, 0].to(device=device, dtype=torch.float64)
            new = video[member, start+1:stop+1, 0].to(device=device, dtype=torch.float64)
            mid, delta = (old + new)/2, new - old
            masks = torch.ones((len(mid), 1, p.n, p.n), device=device, dtype=torch.bool)
            shells, direct = decomposition.increments(mid, delta, masks)
            shells, direct = shells[:, 0, 0], direct[:, 0, 0]  # solver convention, whole box
            torch.testing.assert_close(shells.sum(-1), direct, rtol=1e-8, atol=1e-9)
            residual = max(residual, float((shells.sum(-1)-direct).abs().max()))
            local = -p.dx**2/p.D * (stepper.base.effective_active(mid)*delta).sum((-2,-1))
            nonlocal_ep[member] += shells.sum(0).cpu().numpy()
            local_ep[member] += float(local.sum())
            direct_ep[member] += float(direct.sum())
    duration = intervals * spacing
    nonlocal_epr = nonlocal_ep/duration
    local_epr = local_ep/duration
    total = nonlocal_epr.sum(1)+local_epr
    # Explicit bookkeeping convention: attach the local lambda term to R=0.
    combined = nonlocal_epr.copy()
    combined[:,0] += local_epr
    temporary = folder / "source_distance_reference.tmp.npz"
    np.savez(temporary, radius=decomposition.radii,
             nonlocal_epr=nonlocal_epr, local_epr=local_epr, combined_epr=combined,
             total_epr=total, direct_nonlocal_epr=direct_ep/duration,
             frame_dt=spacing, duration=duration, max_reconstruction_residual=residual,
             convention="solver", region="whole_box", local_assignment="lambda term at R=0",
             input_precision="retained float32 fields evaluated in float64")
    return temporary.replace(folder / "source_distance_reference.npz")


def render_reference(folder):
    import matplotlib.pyplot as plt
    from utils.lorentzian_plots import save, table, sem
    folder = Path(folder)
    with np.load(folder / "source_distance_reference.npz") as data, np.load(folder / "observables.npz") as prediction:
        r, physical = data["radius"], data["combined_epr"]
        learned = prediction["shell_epr"]
        fig, ax = plt.subplots()
        for x, samples, label in [(r, physical, "Source distance + local lambda at R=0"),
                                  (np.arange(learned.shape[1]), learned, "KNEEP branches")]:
            ax.errorbar(x, samples.mean(0), yerr=sem(samples) if len(samples)>1 else None,
                        fmt="o-", capsize=2, label=label)
        ax.axhline(0, color=".5", lw=.7)
        ax.set(xlabel="Shell R (different decomposition definitions)", ylabel="EPR",
               title="Whole-box solver convention; all physical source shells retained")
        ax.legend(fontsize=8)
        save(fig, folder, "source_distance_vs_kneep")
        table(folder, "source_distance_reference",
              ["R", "nonlocal_mean", "local_mean_assigned", "combined_mean", "trajectory_sem"],
              [[int(i), data["nonlocal_epr"][:,i].mean(), data["local_epr"].mean() if i==0 else 0.,
                physical[:,i].mean(), sem(physical)[i]] for i in r])
