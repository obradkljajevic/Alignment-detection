import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

# Road to dataset

data_path = r"C:\Users\Obrad\Desktop\Master rad\Rad\Dataset"

# Transformation

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

# Dataset Loading

train_dataset = datasets.ImageFolder(f"{data_path}\Train", transform=transform)
val_dataset = datasets.ImageFolder(f"{data_path}\Val", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# Choosing model

model = models.resnet50(pretrained=True)
for param in model.parameters():
    param.requires_grad = False  


model.classifier[6] = nn.Linear(4096, 2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Loss

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier[6].parameters(), lr=0.0001)

# Training

epohe = 10
for epoha in range(epohe):
    model.train()
    for slike, oznake in train_loader:
        slike, oznake = slike.to(device), oznake.to(device)
        optimizer.zero_grad()
        izlaz = model(slike)
        loss = criterion(izlaz, oznake)
        loss.backward()
        optimizer.step()
    print(f"Epoha {epoha+1}/{epohe}, Loss: {loss.item():.4f}")

# Evaluation

model.eval()
sve_predikcije = []
sve_oznake = []

with torch.no_grad():
    for slike, oznake in val_loader:
        slike, oznake = slike.to(device), oznake.to(device)
        izlaz = model(slike)
        predikcija = torch.argmax(izlaz, dim=1)
        sve_predikcije.extend(predikcija.cpu().numpy())
        sve_oznake.extend(oznake.cpu().numpy())

f1 = f1_score(sve_oznake, sve_predikcije)
print(f"F1 skor na validaciji: {f1:.4f}")

# Function for picture display with edge dtection

def prikazi_sliku(path):
    slika = cv2.imread(path)
    if slika is None:
        print(f"Ne mogu da otvorim sliku: {path}")
        return

    slika_siva = cv2.cvtColor(slika, cv2.COLOR_BGR2GRAY)
    ivice = cv2.Canny(slika_siva, 100, 200)

    #Conversion toPIL
    
    slika_rgb = cv2.cvtColor(slika, cv2.COLOR_BGR2RGB)
    from PIL import Image
    slika_pil = Image.fromarray(slika_rgb)

    slika_tensor = transform(slika_pil).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        izlaz = model(slika_tensor)
        predikcija = torch.argmax(izlaz, dim=1).item()
        oznaka = "Dobro poravnanje" if predikcija==0 else "Lose poravnanje"

    # Edge display
    
    plt.figure(figsize=(6,6))
    plt.imshow(ivice, cmap='gray')
    plt.title(oznaka)
    plt.axis('off')
    plt.show()
    

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prikaz slike sa AI klasifikacijom")
    parser.add_argument("image_path", type=str, help="Putanja do slike")

    args = parser.parse_args()

    prikazi_sliku(args.image_path)


