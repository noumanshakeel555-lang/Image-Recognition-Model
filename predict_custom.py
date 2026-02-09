import torch
import torchvision.transforms as transforms
from PIL import Image
import sys

from model import CIFAR10CNN

def predict_image(image_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = CIFAR10CNN().to(device)
    model.load_state_dict(torch.load('models/best_model.pth', map_location=device))
    model.eval()
    
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck')
    
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        confidence, predicted = probabilities.max(0)
    
    print(f"\nPrediction: {classes[predicted]}")
    print(f"Confidence: {confidence.item()*100:.2f}%")
    
    print("\nTop 3:")
    probs, indices = torch.topk(probabilities, 3)
    for prob, idx in zip(probs, indices):
        print(f"  {classes[idx]}: {prob.item()*100:.2f}%")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python predict_custom.py <image.jpg>")
        sys.exit(1)
    predict_image(sys.argv[1])