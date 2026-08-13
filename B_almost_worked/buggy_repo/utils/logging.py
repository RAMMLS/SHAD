"""Minimal, deterministic console logging helpers."""


def log_epoch(epoch: int, train_loss: float, validation_accuracy: float, validation_f1: float) -> None:
    """Print one compact training summary."""
    print(
        f"epoch={epoch:02d} train_loss={train_loss:.4f} "
        f"val_accuracy={validation_accuracy:.4f} val_macro_f1={validation_f1:.4f}"
    )
