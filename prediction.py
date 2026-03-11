import torch
from torchvision import transforms , datasets
from torch.utils.data import DataLoader
from model import SimpleCNN
from PIL import Image
device = "cuda" if torch.cuda.is_available() else "cpu"

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((128, 128)),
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

image = Image.open(r"E:\Work\Programs\Python\AI\Deep Learning\Projects\Face mask detection\Face mask\data\Test\without_mask\without_mask_718.jpg" )

def predict_Face_mask(image):
    image = transform(image)
    image = image.unsqueeze(0)
    image = image.to(device)

    with torch.no_grad():
        output = model(image)
        prediction = output.argmax(dim=1).item()
    
        if prediction==1:
            return "Face Without Mask"
        else:
            return "Face With mask"

print("Face Mask Detector")
print("Prediction:" , predict_Face_mask(image))
        


