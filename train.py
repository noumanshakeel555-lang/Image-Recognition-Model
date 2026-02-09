import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

from model import CIFAR10CNN
from data_loader import get_data_loaders

def save_checkpoint(model, optimizer, scheduler, epoch, best_acc, history, filepath='models/checkpoint.pth'):
    """Save training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_acc': best_acc,
        'history': history
    }
    torch.save(checkpoint, filepath)
    print(f"  ✓ Checkpoint saved (epoch {epoch})")

def load_checkpoint(filepath='models/checkpoint.pth'):
    """Load training checkpoint if exists"""
    if os.path.exists(filepath):
        checkpoint = torch.load(filepath)
        print(f"✓ Resuming from epoch {checkpoint['epoch']}")
        return checkpoint
    return None

def train_model(epochs=200, lr=0.1, batch_size=128, device='cuda', resume=True):
    # Setup
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Data
    trainloader, testloader, classes = get_data_loaders(batch_size)
    
    # Model
    model = CIFAR10CNN().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Resume from checkpoint?
    start_epoch = 0
    best_acc = 0.0
    best_test_loss = float('inf')

    patience = 3         # how many epochs to wait
    patience_counter = 0

    history = {
    'train_loss': [],
    'train_acc': [],
    'test_loss': [],
    'test_acc': []
}

    if resume:
        checkpoint = load_checkpoint('models/checkpoint.pth')
        if checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch']
            best_acc = checkpoint['best_acc']
            history = checkpoint['history']
            print(f"  Best accuracy so far: {best_acc:.2f}%")
    
    print(f"\nStarting training from epoch {start_epoch + 1} to {epochs}...")
    
    for epoch in range(start_epoch, epochs):

    # ===== TRAINING =====
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(trainloader, desc=f'Epoch {epoch+1}/{epochs}')
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            pbar.set_postfix({
                'loss': f'{train_loss/len(trainloader):.3f}',
                'acc': f'{100.*correct/total:.2f}%'
            })

        train_acc = 100. * correct / total
        avg_train_loss = train_loss / len(trainloader)

    # ===== TESTING =====
        model.eval()
        test_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        test_acc = 100. * correct / total
        avg_test_loss = test_loss / len(testloader)

    # ===== EARLY STOPPING =====
        min_delta = 0.001

        if avg_test_loss < best_test_loss - min_delta:
            best_test_loss = avg_test_loss
            patience_counter = 0
        else:
            patience_counter += 1

    # ===== UPDATE HISTORY =====
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(avg_test_loss)
        history['test_acc'].append(test_acc)

    # ===== SAVE BEST MODEL =====
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'models/best_model.pth')
            print(f'  ✓ Saved best model with accuracy: {best_acc:.2f}%')

        save_checkpoint(model, optimizer, scheduler, epoch + 1, best_acc, history)

        scheduler.step()

        print(
            f'Epoch {epoch+1}: '
            f'Train Acc: {train_acc:.2f}% | '
            f'Test Acc: {test_acc:.2f}% | '
            f'LR: {scheduler.get_last_lr()[0]:.4f}'
        )

        if patience_counter >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            break

    print(f'\nTraining complete! Best accuracy: {best_acc:.2f}%')
    return history, model

def plot_history(history):
    """Plot training curves"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['test_loss'], label='Test Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Test Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history['train_acc'], label='Train Acc')
    axes[1].plot(history['test_acc'], label='Test Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Test Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Saved training curves to results/training_curves.png")

if __name__ == '__main__':
    # Train with resume capability
    history, model = train_model(epochs=100, resume=True)
    plot_history(history)