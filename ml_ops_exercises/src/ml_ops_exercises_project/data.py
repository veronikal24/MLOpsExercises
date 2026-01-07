from pathlib import Path
import torch
import typer

def normalize(images: torch.Tensor) -> torch.Tensor:
    return (images - images.mean()) / images.std()

def preprocess_data(
    raw_dir: Path = Path("data/corruptmnist_v1"),
    processed_dir: Path = Path("data/corruptmnist_v1/processed"),
) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_images, train_target = [], []
    for i in range(6):
        train_images.append(torch.load(raw_dir / f"train_images_{i}.pt"))
        train_target.append(torch.load(raw_dir / f"train_target_{i}.pt"))

    train_images = torch.cat(train_images).unsqueeze(1).float()
    train_target = torch.cat(train_target).long()

    test_images = torch.load(raw_dir / "test_images.pt").unsqueeze(1).float()
    test_target = torch.load(raw_dir / "test_target.pt").long()

    train_images = normalize(train_images)
    test_images = normalize(test_images)

    torch.save(train_images, processed_dir / "train_images.pt")
    torch.save(train_target, processed_dir / "train_target.pt")
    torch.save(test_images, processed_dir / "test_images.pt")
    torch.save(test_target, processed_dir / "test_target.pt")

def corrupt_mnist(
    processed_dir: Path = Path("data/corruptmnist_v1/processed"),
):
    train_images = torch.load(processed_dir / "train_images.pt")
    train_target = torch.load(processed_dir / "train_target.pt")
    test_images = torch.load(processed_dir / "test_images.pt")
    test_target = torch.load(processed_dir / "test_target.pt")

    return (
        torch.utils.data.TensorDataset(train_images, train_target),
        torch.utils.data.TensorDataset(test_images, test_target),
    )

if __name__ == "__main__":
    app = typer.Typer()
    app.command()(preprocess_data)
    app.command()(corrupt_mnist)
    app()
