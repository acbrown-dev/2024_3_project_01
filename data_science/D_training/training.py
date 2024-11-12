# ensure you've setup the environment so that our repo is installed as a package
import torch
from torch import nn    
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
from data_science.D_training.datasets import TumourSegmentationDataset
from tqdm import tqdm
import matplotlib.pyplot as plt
import time
import numpy as np
import optuna
import segmentation_models_pytorch as smp
'''
Functions to be used in the training loop


'''



class EarlyStopping:
    def __init__(self, patience=5, delta=0):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_score is None:
            self.best_score = val_loss
        elif val_loss > self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_loss
            self.counter = 0

#gpt generated
def train(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for images, masks, _ in tqdm(train_loader,leave=False):
        images, masks = images.to(device), masks.to(device)

        # Zero the parameter gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    
    return running_loss / len(train_loader)

def validate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, masks, _ in val_loader:
            images : torch.Tensor
            masks : torch.Tensor
            images, masks = images.to(device), masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)
            val_loss += loss.item()


            predicted = (outputs > 0.5).float() 
    
            
            # Calculate pixel accuracy
            total += masks.nelement()
            correct += (predicted == masks).sum().item()

    accuracy = 100 * correct / total
    return val_loss / len(val_loader), accuracy