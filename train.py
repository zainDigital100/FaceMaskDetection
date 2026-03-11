import torch
import torch.nn as nn
from torchvision import transforms , datasets
from torch.utils.data import DataLoader
from model import SimpleCNN
import torch.optim as optim
device = "cuda" if torch.cuda.is_available() else "cpu"

from torchvision import transforms

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((128,128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

train_data = datasets.ImageFolder(
    r'E:\Work\Programs\Python\AI\Deep Learning\Projects\Face mask detection\Face mask\data\Train',
    transform=transform
)

train_Loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

model = SimpleCNN().to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters() , lr=0.001)

epochs = 5

for epoch in range(epochs):
    model.train()
    running_loss = 0

    for images , labels in train_Loader:
        images = images.to(device)
        labels = labels.to(device)

        output = model(images)
        optimizer.zero_grad()
        loss = loss_fn(output , labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    print(f"Epoch {epoch+1}/{epochs} | Loss: {running_loss:.4f}")

torch.save(model.state_dict() , r'E:\Work\Programs\Python\AI\Deep Learning\Projects\Face mask detection\model\face_mask.pth')
print("Model is saved as face_mask.pth")