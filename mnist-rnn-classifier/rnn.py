import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt 
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"



#optional:
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

def get_data_loader(batch_size = 64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5), (0.5))
        ])
    train_set = torchvision.datasets.MNIST(root = "./data", train=True, download=True, transform=transform)
    test_set = torchvision.datasets.MNIST(root = "./data", train=False, download=True, transform=transform)
    
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size,shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size,shuffle=False)
    return train_loader, test_loader
get_data_loader()

def visualize_samples(loader, n=4):
  for images, labels in loader:
    break  # ilk batch'i alır almaz döngüden çıkar

  fig, axes = plt.subplots(1, n, figsize=(10, 5))
  for i in range(n):
    axes[i].imshow(images[i].squeeze(), cmap="gray")
    axes[i].set_title(f"Label: {labels[i].item()}")
    axes[i].axis("off")

  plt.tight_layout()
  plt.show()


train_loader, test_loader = get_data_loader()
visualize_samples(test_loader, 4)

class RNN(nn.Module):
    
    def __init__(self):
         super().__init__()
         
         
         self.rnn = nn.RNN(1, 16, 1, batch_first=True)
         self.flatten = nn.Flatten()
         self.fc1 = nn.Linear(28*28*16,128)
         self.relu = nn.ReLU()
         self.fc2 = nn.Linear(128, 64)
         self.fc3 = nn.Linear(64, 10)
               
    def forward(self,x):
# x: (batch, 1, 28, 28) -> (batch, 784, 1)
        
        x = x.view(x.size(0), 28 * 28, 1)
        x, _ = self.rnn(x)
        
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return(x)
    
model = RNN().to(device)
criterion = nn.CrossEntropyLoss() #♠ multi class classification problems
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001) # update weights with adam

def train_model(model, train_loader, criterion, optimizer, epochs = 10):
    model.train()
    train_losses = []
    
    for epoch in range(epochs):
        total_loss = 0
        
        for images, labels in train_loader:
            images,labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            predections = model(images)
            loss = criterion(predections,labels)
            loss.backward()
            optimizer.step()
            
            total_loss = total_loss + loss.item()
            
        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch{epoch+1}/{epochs}, loss: {avg_loss :.3f}")
        
    plt.figure()
    plt.plot(range(1,epochs+1), train_losses, marker = 'o', linestyle = "-", label = "Train Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.show()

train_model(model, train_loader, criterion, optimizer)

def test_model(model, test_loader, tip):
    model.eval()
    correct = 0 #doğgru tahmin sayacı
    total = 0 # top veri sayacı

    with torch.no_grad(): # gradyan hesaplama gereksiz olduğundan kapattık
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            predections = model(images)
            _, predicted = torch.max(predections, 1)# en yuksek sınıfın etiketini bul
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"{tip} accuracy: {100*correct/total:.3f}%")
    
test_model(model, test_loader,'Test')
test_model(model, train_loader,'Train')

            