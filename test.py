import torch
from torchvision import transforms , datasets
from torch.utils.data import DataLoader
from model import SimpleCNN

device = "cuda" if torch.cuda.is_available() else "cpu"

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

test_data = datasets.ImageFolder(
    r'E:\Work\Programs\Python\AI\Deep Learning\Projects\Face mask detection\Face mask\data\Test',
    transform= transform)

test_loader = DataLoader(
    test_data,
    batch_size=64,
    shuffle=False
)

model = SimpleCNN().to(device)
model.load_state_dict(torch.load(r'E:\Work\Programs\Python\AI\Deep Learning\Projects\Face mask detection\model\face_mask.pth',
                      ))

model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images , labels in test_loader:
        images = images.to(device)
        labels =  labels.to(device)

        output = model(images)

        predictions = output.argmax(dim=1)

        correct += (predictions==labels).sum().item()
        total +=labels.size(0)

accuracy = correct /total *100

print(f"Test accuracy:{accuracy:.2f}")

