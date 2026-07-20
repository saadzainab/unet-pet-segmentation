import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import functional as TF
import matplotlib.pyplot as plt
from Unet1 import UNet
from diceloss import dice_loss

# ==== DEBUG MODE SETTINGS ====
# Set DEBUG = False once training works and you're ready for a full run
DEBUG = True
IMG_SIZE = 128 if DEBUG else 256
SUBSET_SIZE = 200 if DEBUG else None   # None = use full dataset
EPOCHS = 3 if DEBUG else 10
# ==============================

dataset = OxfordIIITPet(
    root="./data",
    download=True,
    target_types="segmentation"
)

# **** Visualizing the dataset ****
image, mask = dataset[0]

print(type(image))
print(type(mask))

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Image")
plt.subplot(1, 2, 2)
plt.imshow(mask)
plt.title("Mask")
plt.savefig("sample_visualization.png")
plt.show(block=False)
plt.pause(2)
plt.close()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
print("CUDA available:", torch.cuda.is_available())


# *** Dataset class ***
class PetDataset(Dataset):

    def __init__(self, dataset, img_size=256):
        self.dataset = dataset
        self.img_size = img_size

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, mask = self.dataset[idx]

        image = TF.resize(image, (self.img_size, self.img_size))
        mask = TF.resize(
            mask,
            (self.img_size, self.img_size),
            interpolation=TF.InterpolationMode.NEAREST
        )

        image = TF.to_tensor(image)

        mask = TF.pil_to_tensor(mask)
        mask = mask.float()

        # Pet = 1, everything else = 0
        mask = (mask == 1).float()

        return image, mask


traindataset = PetDataset(dataset, img_size=IMG_SIZE)

if SUBSET_SIZE is not None:
    traindataset = Subset(traindataset, range(SUBSET_SIZE))
    print(f"DEBUG mode: using subset of {SUBSET_SIZE} images, size {IMG_SIZE}x{IMG_SIZE}")

dataloader = DataLoader(traindataset, batch_size=4, shuffle=True)

images, masks = next(iter(dataloader))
print("Batch image shape:", images.shape)
print("Batch mask shape:", masks.shape)


# *** Model, loss, optimizer ***
model = UNet().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
bce_loss = nn.BCEWithLogitsLoss()


def loss_function(pred, target):
    bce = bce_loss(pred, target)
    dice = dice_loss(pred, target)
    return bce + dice


print(f"\nStarting training for {EPOCHS} epochs, {len(dataloader)} batches/epoch...\n")

for epoch in range(EPOCHS):

    model.train()
    running_loss = 0

    for batch_idx, (images, masks) in enumerate(dataloader):

        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        loss = loss_function(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        print(f"  Epoch {epoch+1}/{EPOCHS}, Batch {batch_idx+1}/{len(dataloader)}, Loss: {loss.item():.4f}")

    print(f"Epoch {epoch+1}/{EPOCHS} complete. Avg Loss: {running_loss/len(dataloader):.4f}\n")

torch.save(model.state_dict(), "unet_pet_segmentation.pth")
print("Model saved to unet_pet_segmentation.pth")

# **** Visualize predictions ****
model.eval()

images, masks = next(iter(dataloader))
images = images.to(device)
masks = masks.to(device)

with torch.no_grad():
    outputs = model(images)
    preds = torch.sigmoid(outputs)
    preds = (preds > 0.5).float()

# move to cpu for plotting
images = images.cpu()
masks = masks.cpu()
preds = preds.cpu()

num_samples = min(4, images.shape[0])

plt.figure(figsize=(12, 4 * num_samples))

for i in range(num_samples):
    img = images[i].permute(1, 2, 0).numpy()   # CHW -> HWC
    gt = masks[i][0].numpy()                   # remove channel dim
    pred = preds[i][0].numpy()

    plt.subplot(num_samples, 3, i*3 + 1)
    plt.imshow(img)
    plt.title("Image")
    plt.axis("off")

    plt.subplot(num_samples, 3, i*3 + 2)
    plt.imshow(gt, cmap="gray")
    plt.title("Ground Truth")
    plt.axis("off")

    plt.subplot(num_samples, 3, i*3 + 3)
    plt.imshow(pred, cmap="gray")
    plt.title("Prediction")
    plt.axis("off")

plt.tight_layout()
plt.savefig("prediction_results.png")
print("Saved predictions to prediction_results.png")
plt.show(block=False)
plt.pause(3)
plt.close()