"""Independent training processes sharing one allocated CUDA device."""

import multiprocessing as mp
import traceback
from multiprocessing.connection import wait
from pathlib import Path

import torch

from ..models.ensemble import Ensemble
from .config import resolve_device
from .reporting import report_epoch


def _worker(sender, member_dir, seed, records, config, validation, options):
    from .trainer import train_member

    try:
        torch.set_num_threads(1)
        torch.cuda.set_device(options["device"])

        def progress(row):
            sender.send(("epoch", row))

        _, metadata = train_member(
            records, config, validation, seed=seed, run_dir=member_dir,
            progress=progress, **options,
        )
        sender.send(("done", metadata))
    except Exception:
        sender.send(("error", traceback.format_exc()))
    finally:
        sender.close()


def train_on_one_gpu(records, config, validation, seeds, progress, run_dir, options):
    if run_dir is None:
        raise ValueError("Parallel training needs a run_dir for the member checkpoints.")
    device = torch.device(resolve_device(options.get("device", "cuda")))
    if device.type != "cuda":
        raise ValueError("Parallel training requires one visible CUDA GPU.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    options = dict(options, device=str(device))
    log_every = options.pop("log_every", 0)
    if type(log_every) is not int or log_every < 0:
        raise ValueError("log_every must be a nonnegative integer")

    root = Path(run_dir)
    member_dirs = [root / f"member_{i}" for i in range(len(seeds))]
    for path in [root / "ensemble.json", *member_dirs]:
        if path.exists():
            raise FileExistsError(f"{path} already exists. Choose a fresh ensemble run_dir.")
    root.mkdir(parents=True, exist_ok=True)
    for path in member_dirs:
        path.mkdir()  # Claim every member directory before any training starts.

    ctx = mp.get_context("spawn")
    processes, readers = [], {}
    metadata = [None] * len(seeds)
    selection = "validation" if validation else "training"
    monitor = options.get("monitor", "loss")
    try:
        for i, seed in enumerate(seeds):
            reader, sender = ctx.Pipe(duplex=False)
            readers[reader] = i
            process = ctx.Process(target=_worker, args=(
                sender, member_dirs[i], seed, records, config, validation, options,
            ))
            try:
                process.start()
                processes.append(process)
            finally:
                sender.close()

        while readers:
            for reader in wait(readers):
                i = readers[reader]
                try:
                    event, data = reader.recv()
                except EOFError as exc:
                    raise RuntimeError(f"Member {i} (seed {seeds[i]}) exited unexpectedly.") from exc
                if event == "error":
                    raise RuntimeError(f"Member {i} (seed {seeds[i]}) failed:\n{data}")
                if event == "epoch":
                    if log_every and data["epoch"] % log_every == 0:
                        print(f"Member {i} | ", end="")
                        report_epoch(data, None, log_every, selection, monitor)
                    if progress is not None:
                        progress(i, data)
                elif event == "done":
                    metadata[i] = data
                    readers.pop(reader)
                    reader.close()
        for i, process in enumerate(processes):
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f"Member {i} exited with status {process.exitcode}.")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
        for reader in readers:
            reader.close()

    paths = [directory / "best.pt" for directory in member_dirs]
    ensemble = Ensemble.load(paths, device=str(device))
    ensemble._write_manifest(root, [str(path.relative_to(root)) for path in paths])
    return ensemble, metadata
