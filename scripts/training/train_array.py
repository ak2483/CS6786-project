"""Prepare, train independent members, and finalize a shared ensemble run."""

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
from _experiment import load_config, select_records

from mfip import ModelConfig, load_member, save_member, train_member
from training_data import Benchmark


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'member', 'finalize'])
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--config', default='configs/seed_training_gpu.yaml')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--no-early-stopping', action='store_true')
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.action == 'prepare':
        config = load_config(args.config)
        if args.epochs is not None:
            config['training']['epochs'] = args.epochs
        if args.no_early_stopping:
            config['training']['patience'] = None
        from _experiment import resolve_config
        config['output'] = str(run)
        config = resolve_config(config)
        _, _, state = select_records(Benchmark(config['data_root']), config)
        run.mkdir(parents=True, exist_ok=False)
        (run / 'checkpoints').mkdir()
        (run / 'logs').mkdir()
        write_json(run / 'settings.json', config)
        write_json(run / 'oracle_state.json', state)
        print('Prepared:', run, flush=True)
        return

    settings_bytes = (run / 'settings.json').read_bytes()
    digest = hashlib.sha256(settings_bytes).hexdigest()
    config = json.loads(settings_bytes)
    seeds = config['member_seeds']
    torch.set_num_threads(config['threads'])
    if args.action == 'member':
        if args.index is None or not 0 <= args.index < len(seeds):
            parser.error('--index must select one configured member')
        # POSIX advisory locks are released even if Slurm terminates a process.
        import fcntl
        with (run / f'.member_{args.index}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            checkpoint = run / 'checkpoints' / f'member_{args.index}.pt'
            if checkpoint.exists():
                _, info = load_member(checkpoint, device='cpu')
                if info.get('settings_sha256') != digest or info['seed'] != seeds[args.index]:
                    raise ValueError('Existing checkpoint belongs to different settings')
                print('Already completed:', checkpoint)
                return
            records, validation, state = select_records(Benchmark(config['data_root']), config)
            if state != json.loads((run / 'oracle_state.json').read_text()):
                raise ValueError('Data/oracle state changed since preparation')
            history = []
            start = time.perf_counter()

            def progress(row):
                history.append(row)
                write_json(run / f'history_{args.index}.json', history)
                if row['epoch'] % 5 == 0:
                    print(json.dumps({'member': args.index, 'elapsed_s': time.perf_counter()-start,
                                      **row}), flush=True)

            def save_partial(model, snapshot):
                # Partial models are kept separate from successfully completed members.
                partial = run / "partial_checkpoints" / f"member_{args.index}.pt"
                temporary = partial.with_suffix(".pt.tmp")
                info = dict(snapshot, seed=seeds[args.index], settings_sha256=digest,
                            training_complete=False, history=list(history))
                save_member(model, temporary, info)
                temporary.replace(partial)

            model, info = train_member(records, ModelConfig(**config['model']), validation,
                                       seed=seeds[args.index], progress=progress, checkpoint_callback=save_partial,
                                       **config['training'])
            if (run / 'settings.json').read_bytes() != settings_bytes:
                raise ValueError('Settings changed during training')
            info.update(settings_sha256=digest, elapsed_seconds=time.perf_counter()-start,
                        slurm_job_id=os.environ.get('SLURM_JOB_ID'))
            temporary = checkpoint.with_suffix('.pt.tmp')
            save_member(model, temporary, info)
            temporary.replace(checkpoint)
            print('Saved:', checkpoint, flush=True)
        return

    manifest = run / 'checkpoints' / 'ensemble.json'
    if manifest.exists():
        raise FileExistsError('Ensemble already finalized: ' + str(manifest))
    names = [f'member_{i}.pt' for i in range(len(seeds))]
    for index, name in enumerate(names):
        model, info = load_member(run / 'checkpoints' / name, device='cpu')
        if (info.get('settings_sha256') != digest or info['seed'] != seeds[index]
                or asdict(model.config) != asdict(ModelConfig(**config['model']))):
            raise ValueError('Member/settings mismatch: ' + name)
        del model
    write_json(manifest, {'format': 'mfip-ensemble-v1', 'fidelities': ['pbe', 'r2scan'],
                          'members': names, 'seeds': seeds})
    print('Ensemble ready:', run)


if __name__ == '__main__':
    main()
