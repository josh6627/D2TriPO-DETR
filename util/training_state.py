"""Restore optimizer and epoch scheduler state without changing learning rates."""

from pathlib import Path


def training_checkpoint_paths(output_dir, epoch, total_epochs, interval=1):
    """Always save the latest state; retain periodic and final numbered copies."""
    if interval < 1:
        raise ValueError('save_checkpoint_interval must be positive')
    output_dir = Path(output_dir)
    paths = [output_dir / 'checkpoint.pth']
    if (epoch + 1) % interval == 0 or epoch + 1 == total_epochs:
        paths.append(output_dir / f'checkpoint{epoch:04}.pth')
    return paths


def restore_training_state(optimizer, lr_scheduler, checkpoint, reset_lr=False):
    """Optionally restart the configured LR schedule, retaining optimizer history."""
    configured_rates = [group['lr'] for group in optimizer.param_groups]
    configured_schedule = lr_scheduler.state_dict()
    optimizer.load_state_dict(checkpoint['optimizer'])
    if reset_lr:
        for group, rate in zip(optimizer.param_groups, configured_rates):
            group['lr'] = rate
            group['initial_lr'] = rate
        lr_scheduler.load_state_dict(configured_schedule)
        return checkpoint['epoch'] + 1
    lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
    if not checkpoint.get('lr_scheduler_stepped', False):
        # Older main.py checkpoints were written before the end-of-epoch step.
        # Complete that pending step, including a decay at a schedule boundary.
        lr_scheduler.step()
    return checkpoint['epoch'] + 1
