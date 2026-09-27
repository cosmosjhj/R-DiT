"""Durable rolling recovery snapshots plus permanent milestone checkpoints."""
import os
from pathlib import Path
import pickle
import warnings

import torch


REQUIRED_STATE = ('model', 'ema', 'opt', 'rng', 'latent_stats', 'config', 'step', 'epoch', 'batch_offset')


def sync_directory(folder):
    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_save(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    if path.is_symlink() or temporary.is_symlink():
        raise ValueError('Checkpoint paths must not be symlinks')
    try:
        with temporary.open('wb') as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        sync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def save_checkpoint(state, folder, milestone=False, recovery=True):
    folder = Path(folder)
    path = folder / (f"{state['step']:07d}.pt" if milestone else 'latest.pt')
    atomic_save(state, path)
    if milestone and recovery:
        # Share storage at milestones; the next rolling save replaces only this link.
        latest = folder / 'latest.pt'
        temporary = folder / 'latest.pt.link.tmp'
        if latest.is_symlink() or temporary.is_symlink():
            raise ValueError('Checkpoint paths must not be symlinks')
        temporary.unlink(missing_ok=True)
        os.link(path, temporary)
        temporary.replace(latest)
        sync_directory(folder)
    return path


def select_checkpoint(folder):
    folder = Path(folder)
    candidates = list(folder.glob('[0-9]' * 7 + '.pt'))
    latest = folder / 'latest.pt'
    if latest.exists():
        candidates.append(latest)
    valid = []
    for path in candidates:
        if path.is_symlink():
            raise ValueError(f'Checkpoint is a symlink: {path}')
        try:
            state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
            if not isinstance(state, dict) or any(key not in state for key in REQUIRED_STATE):
                raise ValueError('Incomplete recovery state')
            step = state['step']
            if type(step) is not int or step < 0 or (path.name != 'latest.pt' and int(path.stem) != step):
                raise ValueError('Checkpoint step and filename disagree')
            valid.append((step, path.name != 'latest.pt', path))
            del state
        except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError) as error:
            warnings.warn(f'Ignoring unreadable checkpoint {path}: {error}')
    if not valid:
        return None
    step, _, path = max(valid)
    return path, step
