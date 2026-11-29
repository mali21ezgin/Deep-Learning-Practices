import torch
import torchvision
import  torchvision.transforms as transforms
import matplotlib.pyplot as plt
import torch.nn as nn


device = torch.device("cuda")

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

def get_data_loaders(batch_size = 64):
    transform = torchvision.transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
        ])
    
    train_set = torchvision.datasets.FashionMNIST(root= "./data" , train = True, transform=transform, download= True)
    test_set= torchvision.datasets.FashionMNIST(root= "./data" , train = False, transform=transform, download= True)
    
    train_loader = torch.utils.data.DataLoader(train_set,batch_size = batch_size, shuffle= True)
    test_loader = torch.utils.data.DataLoader(test_set,batch_size = batch_size, shuffle= False)
    
    return train_loader, test_loader

def visualize_samples(loader, n=4):
    for images, labels in loader:
        break
    fig, axes = plt.subplots(1,n,figsize = (10,5))
    for i in range(n):
        axes[i].imshow(images[i].squeeze(), cmap = "grey")
        axes[i].set_title(f"Label: {FASHION_CLASSES[labels[i].item()]}")
        axes[i].axis("off")        

        
    plt.tight_layout()
    plt.show()
        
    print(images[0].shape)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size = 3, padding = 1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size = 2, stride= 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size = 3, padding = 1)
        self.dropout = nn.Dropout(0.2)
          
        
        
        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(64*7*7,128)
        self.fc2 = nn.Linear(128,10)
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self. relu(x)
        x = self. pool(x)
        
        x = self.flatten(x)
        
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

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

    



if __name__ == "__main__":
    train_loader, test_loader= get_data_loaders()
    visualize_samples(train_loader, n=4)
    model = CNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)
    criterion = nn.CrossEntropyLoss()
    train_model(model, train_loader, criterion, optimizer)
    test_model(model, test_loader)


    
    