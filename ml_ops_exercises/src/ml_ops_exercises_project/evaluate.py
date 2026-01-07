from pathlib import Path

import torch
import typer

from ml_ops_exercises_project.model import Model
from ml_ops_exercises_project.data import corrupt_mnist

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

app = typer.Typer()


@app.command()
def evaluate(
    model_checkpoint: Path = typer.Argument(..., exists=True, readable=True),
    processed_dir: Path = typer.Option(
        Path("data/corruptmnist_v1/processed"),
        "--processed-dir",
        help="Directory containing processed *.pt files",
    ),
    batch_size: int = typer.Option(32, "--batch-size"),
) -> None:
    """Evaluate a trained model checkpoint on the test set."""
    print("Evaluating like my life depended on it")
    print(f"Checkpoint: {model_checkpoint}")
    print(f"Device: {DEVICE}")
    print(f"Processed dir: {processed_dir}")

    # Load model + weights safely across CPU/GPU/MPS
    model = Model().to(DEVICE)
    state_dict = torch.load(model_checkpoint, map_location=DEVICE)
    model.load_state_dict(state_dict)

    # This requires corrupt_mnist() to accept processed_dir (see note below)
    _, test_set = corrupt_mnist(processed_dir=processed_dir)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size)

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for img, target in test_loader:
            img, target = img.to(DEVICE), target.to(DEVICE)
            y_pred = model(img)
            correct += (y_pred.argmax(dim=1) == target).sum().item()
            total += target.size(0)

    print(f"Test accuracy: {correct / total:.4f}")


if __name__ == "__main__":
    app()
