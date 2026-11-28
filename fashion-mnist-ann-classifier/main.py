import torch
import matplotlib.pyplot as plt
import torchvision .transforms as transforms
import torchvision
import torch.nn as nn
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

FASHION_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
    ]

def get_data_loader(batch_size = 64):
    transform= transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5), (0.5))
        ])
    
    train_set = torchvision.datasets.FashionMNIST(root = "./data2", train=  True, transform = transform, download = True)
    test_set = torchvision.datasets.FashionMNIST(root= "./data2", train=  False, transform = transform, download = True)
    
    train_loader = torch.utils.data.DataLoader(train_set, batch_size = batch_size, shuffle= True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size = batch_size, shuffle= False)
    
    return train_loader,test_loader


train_loader,test_loader = get_data_loader()

def visualize_samples(loader, n=4):
    for images, labels in loader:
        break
    
    fig, axes = plt.subplots(1,n,figsize = (10,5))
    for i in range(n):
        axes[i].imshow(images[i].squeeze(), cmap = "gray" )
        axes[i].set_title(f"Label: {FASHION_CLASSES[labels[i].item()]} ({labels[i].item()})")
        axes[i].axis("off")
        
    plt.tight_layout()
    plt.show()
    print(images[0].shape)
    
visualize_samples(test_loader, 4)

class NeuralNetwork(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        self.flatten = nn.Flatten()
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(28*28,128)
        self.fc2 = nn.Linear(128,64)
        self.fc3 = nn.Linear(64, 10)
        
        
    
    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

model = NeuralNetwork().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)
criterion = nn.CrossEntropyLoss()

def train_model(model, train_loader, criterion, optimizer, epochs = 10):
    model.train()
    train_losses = []
    
    for epoch in range(epochs):
        total_loss = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device) 
            optimizer.zero_grad()
            predections = model(images)
            loss = criterion(predections, labels)
            loss.backward()
            optimizer.step()
            
            total_loss = total_loss + loss.item()
            
        avg_loss = total_loss/len(train_loader) 
        train_losses.append(avg_loss)
        print(f"Epochs {epoch+1}/{epochs}, loss : {avg_loss:.3f}")
    
    plt.figure()
    plt.plot(range(1, epochs +1),train_losses  ,linestyle = "-", label = "Train Loss", marker = "o")
    plt.ylabel("Loss")
    plt.xlabel("Epochs") 
        
    plt.title("Training Loss")
    plt.legend()
    plt.show()
    
train_model(model, train_loader, criterion, optimizer)

def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            predections = model(images)
            _, predicted = torch.max(predections, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"Test accuracy: {100*correct/total:.3f}%")
test_model(model, test_loader)
        
        
        
