"""Restrict generated training figures to the requested seven."""
KEEP={'01_train_loss.png','02_validation_accuracy.png','03_validation_loss.png','20_worker_validation.png','21_worker_validation_loss.png','22_accuracy_dispersion.png','23_accuracy_std.png'}
def prune(folder):
    for f in folder.glob('*.png'):
        if f.name not in KEEP and f.name[:2].isdigit():f.unlink()
