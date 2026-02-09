import torch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import os

from model import CIFAR10CNN
from data_loader import get_data_loaders

def evaluate_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    _, testloader, classes = get_data_loaders(batch_size=100)
    
    # Load model
    model = CIFAR10CNN().to(device)
    model.load_state_dict(torch.load('models/best_model.pth'))
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(all_targets, all_preds, target_names=classes))
    
    # Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Visualize predictions
    visualize_predictions(model, testloader, classes, device)
    
    return all_preds, all_targets

def visualize_predictions(model, testloader, classes, device, num_images=16):
    """Visualize model predictions on test images"""
    dataiter = iter(testloader)
    images, labels = next(dataiter)
    
    # Get predictions
    images = images[:num_images].to(device)
    labels = labels[:num_images]
    
    with torch.no_grad():
        outputs = model(images)
        _, predicted = outputs.max(1)
    
    # Denormalize for display
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
    images = images.cpu() * std + mean
    images = torch.clamp(images, 0, 1)
    
    # Plot
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.flatten()
    
    for idx, (img, label, pred) in enumerate(zip(images, labels, predicted)):
        ax = axes[idx]
        img = img.permute(1, 2, 0).numpy()
        ax.imshow(img)
        color = 'green' if pred == label else 'red'
        ax.set_title(f'True: {classes[label]}\nPred: {classes[pred]}', 
                    color=color, fontsize=10)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('results/predictions.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Saved prediction visualizations to results/predictions.png")

if __name__ == '__main__':
    evaluate_model()