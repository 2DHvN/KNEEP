"""Single-node process dispatch for independent Lorentzian simulation batches."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import torch


def devices_for(target, count):
    if count < 1:
        raise ValueError("--num-gpus must be positive")
    if count == 1:
        return [str(target)]
    first = target.index or 0
    if target.type != "cuda" or first + count > torch.cuda.device_count():
        raise ValueError(f"Requested {count} GPUs from {target}, visible GPUs: {torch.cuda.device_count()}")
    return [f"cuda:{i}" for i in range(first, first + count)]


def member_batches(members, workers):
    workers = min(members, workers)
    size, extra = divmod(members, workers)
    return [size + int(i < extra) for i in range(workers)]


def _run_group(worker, jobs, device, threads):
    torch.set_num_threads(threads)
    target = torch.device(device)
    if target.type == "cuda":
        torch.cuda.set_device(target)
    return [(i, worker(job, target)) for i, job in jobs]


def dispatch(worker, jobs, devices, threads):
    indexed = list(enumerate(jobs))
    groups = [indexed[i::len(devices)] for i in range(min(len(indexed), len(devices)))]
    if not groups:
        return []
    if len(groups) == 1:
        return [value for _, value in _run_group(worker, groups[0], devices[0], threads)]
    with ProcessPoolExecutor(len(groups), mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(_run_group, worker, group, device, threads)
                   for group, device in zip(groups, devices)]
        values = [item for future in futures for item in future.result()]
    return [value for _, value in sorted(values, key=lambda item: item[0])]
