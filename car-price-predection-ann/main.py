import os
import kagglehub
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

device = torch.device("cuda")
print (device)

class CarDataset(torch.utils.data.Dataset):
    def __init__(self, features, targets):
        self.features = torch.tensor(features,dtype = torch.float32 )
        self.targets = torch.tensor(targets, dtype = torch.float32).unsqueeze(1)
    def __len__(self):
        return len(self.features)
    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


def get_data_loader(batch_size = 64):
    print("dataset is loading")
    path = kagglehub.dataset_download("akshaydattatraykhare/car-details-dataset")
    csv_file = os.path.join(path, "CAR DETAILS FROM CAR DEKHO.csv")
    db = pd.read_csv(csv_file)
    
    y = db["selling_price"]
    X = db.drop(["selling_price","name" ],axis = 1)
    X["name"] = db.name.str.split().str[0]
    X = pd.get_dummies(X,drop_first=True )
    eksikVeri = db.isna().any().any()
    print(f"eksik veri var mı ? {eksikVeri}")
    
    X_train, X_test, y_train, y_test = train_test_split(X,y , test_size=0.2, random_state=42)
    

    input_dim = X.shape[1]
    X_train = X_train.values.astype(np.float32)
    X_test = X_test.values.astype(np.float32)
    y_train = y_train.values.astype(np.float32)
    y_test = y_test.values.astype(np.float32)
    
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    
    y_scaler = StandardScaler()
    y_train_sc = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_test_sc = y_scaler.transform(y_test.reshape(-1, 1)).ravel()
    
    train_set = CarDataset(X_train_sc,y_train_sc)
    test_set = CarDataset(X_test_sc, y_test_sc)
    
    train_loader = torch.utils.data.DataLoader(train_set, batch_size = batch_size,shuffle =True)
    test_loader  = torch.utils.data.DataLoader(test_set, batch_size = batch_size, shuffle= False)
    
    return train_loader, test_loader, input_dim, y_scaler



class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.layer1 = nn.Linear(input_dim, 64)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(64, 32)
        self.layer3 = nn.Linear(32, 1)
        
    def forward(self, x):
        x = self.layer1(x)
        x=self.relu(x)
        x = self.layer2(x)
        x=self.relu(x)
        x = self.layer3(x)
        return x 
    

print("the training is starting")

def train_model(model,train_loader, criterion, optimizer, epochs = 250 ):
    model.train()
    train_losses = []

    for epoch in range(epochs):
        total_loss = 0
    
        for features,targets in train_loader:
            
            features = features.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            predections = model(features)
            loss = criterion(predections, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        avg_loss = total_loss  /len(train_loader)
        train_losses.append(avg_loss)
        print(f"epch: {epoch+1}/{epochs}, loss = {avg_loss:.3f} ")
        
    plt.figure()
    plt.plot(range(1,epochs+1), train_losses, marker = "o", linestyle = '-', label = "Train loss")
    plt.xlabel("epochs")
    plt.ylabel("yplot")
    plt.title("traning loss")
    plt.legend()
    plt.show()



def test_model(model, test_loader, criterion, y_scaler):
    model.eval()  # Modeli değerlendirme moduna alıyoruz
    total_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad(): # Test aşamasında gradyan hesaplamaya gerek yoktur (bellek kazandırır)
        for features, targets in test_loader:
            features = features.to(device)
            targets = targets.to(device)
            
            # Tahmin yap
            predictions = model(features)
            
            # Hatayı hesapla
            loss = criterion(predictions, targets)
            total_loss += loss.item()
            
            all_preds.append(predictions.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            
    avg_test_loss = total_loss / len(test_loader)     
    # Ortalama test kaybını hesapla
    preds_real = y_scaler.inverse_transform(np.vstack(all_preds))
    targets_real = y_scaler.inverse_transform(np.vstack(all_targets))
    real_mse = np.mean((targets_real - preds_real) ** 2)
    real_rmse = np.sqrt(real_mse)
    
    
    
    print(f"Test Ortalama Hatası (Ölçekli MSE): {avg_test_loss:.4f}")
    print(f"Gerçek Fiyat Test MSE:  {real_mse:.2f}")
    print(f"Gerçek Fiyat Test RMSE: {real_rmse:.2f}")



if __name__ == "__main__":
    train_loader, test_loader, input_dim, y_scaler = get_data_loader()
    model = NeuralNetwork().to(device)
    print(model)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)
    
    train_model(model, train_loader, criterion,optimizer)
    
    test_model(model, test_loader, criterion, y_scaler)


    
            
        