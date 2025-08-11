#imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
from Models import SimpleCNN, QNN, save_model
from Train import train, evaluate
from Attacks import ClassC

from Data import IrisDataset

from tqdm import tqdm


########################################################################################################

if __name__ == "__main__":
    # Load data
    iris = load_iris()
    X = iris.data
    y = iris.target

    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Datasets and Loaders
    train_dataset = IrisDataset(X_train, y_train)
    test_dataset = IrisDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # Model setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = QNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    '''
    # Training loop
    for epoch in tqdm(range(20)):
        train_loss, train_acc = train(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        print(f"Epoch {epoch+1:02d}: "
              f"Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.2%} | "
              f"Test Loss = {test_loss:.4f}, Test Acc = {test_acc:.2%}")

    # Save the model
    model_path = save_model(model)
    print("Model saved to iris_model.pth")
    '''
    ## Attack vs not-attacked
    #print("Starting attack")
#%%    
    model = QNN()
    model.load_state_dict(torch.load('models/1752007691.6071603.qnn.pth', weights_only = True))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test Loss = {test_loss:.4f}, Test Acc = {test_acc:.2%}")
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    