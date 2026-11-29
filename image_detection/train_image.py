
from pathlib import Path
import time
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# Paths
ROOT = Path("datasets/images")
OUT = Path("artifacts")
OUT.mkdir(exist_ok=True, parents=True)

# CPU or GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CPU-friendly settings
EPOCHS = 5
IMAGE_SIZE = 160
BATCH_SIZE = 8 if device.type == "cpu" else 16

print("Device:", device)
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)

# Image preprocessing
train_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

val_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Load datasets
train_ds = datasets.ImageFolder(ROOT / "train", transform=train_tf)
val_ds = datasets.ImageFolder(ROOT / "val", transform=val_tf)

print("Classes:", train_ds.class_to_idx)
print("Training images:", len(train_ds))
print("Validation images:", len(val_ds))

if len(train_ds) == 0 or len(val_ds) == 0:
    raise ValueError("Training or validation dataset is empty.")

if train_ds.class_to_idx != val_ds.class_to_idx:
    raise ValueError("Training and validation classes do not match.")

# Load data
train_dl = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_dl = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Load pretrained EfficientNet-B0
model = models.efficientnet_b0(
    weights=models.EfficientNet_B0_Weights.DEFAULT
)

# Freeze feature extraction layers
for param in model.features.parameters():
    param.requires_grad = False

# Replace final classification layer
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    2
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.classifier.parameters(),
    lr=0.001
)

best_accuracy = 0.0

# Training loop
for epoch in range(EPOCHS):

    start_time = time.time()

    model.train()
    model.features.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_dl:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    train_loss = total_loss / total
    train_accuracy = correct / total

    # Validation
    model.eval()
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_dl:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            val_correct += (
                outputs.argmax(1) == labels
            ).sum().item()

            val_total += labels.size(0)

    val_accuracy = val_correct / val_total

    elapsed = time.time() - start_time

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.4f} | "
        f"Validation Accuracy: {val_accuracy:.4f} | "
        f"Time: {elapsed:.1f}s"
    )

    # Save best model
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            {
                "model_state": model.state_dict(),
                "class_to_idx": train_ds.class_to_idx,
                "image_size": IMAGE_SIZE
            },
            OUT / "image_model.pth"
        )

        print("Best model saved!")

print("Training completed!")
print("Best validation accuracy:", best_accuracy)
