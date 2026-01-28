#!/usr/bin/env python
# coding: utf-8

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import numpy as np
import pickle
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

from model import ProteinLipidBinder
from dataset import CustomDatasetByProtein, collate_fn

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets.float(), reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        return F_loss.mean()

class EarlyStopping:
    def __init__(self, patience=5, delta=0.001):
        self.patience = patience
        self.delta = delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_score):
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0

def evaluate(model, loader, device):
    model.eval()
    sigmoid = nn.Sigmoid()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            accs, seqs, labels, features, mask = batch
            batch_features = {}
            for key in ['prottrans', 'pssm', 'hhm', 'ss', 'rsa']:
                batch_features[key] = torch.stack([f[key] for f in features], dim=0).to(device)
            labels = labels.to(device)
            mask = mask.to(device)
            logits = model(batch_features, mask)
            probs = sigmoid(logits)
            all_preds.append(probs[mask].cpu().numpy())
            all_labels.append(labels[mask].cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    auroc = roc_auc_score(all_labels, all_preds)
    precisions, recalls, _ = precision_recall_curve(all_labels, all_preds)
    auprc = auc(recalls, precisions)
    return auroc, auprc

def train(model, train_loader, val_loader, device, config):
    optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    scaler = GradScaler()
    focal_loss = FocalLoss(alpha=0.70, gamma=2.0)
    early_stopping = EarlyStopping(patience=10)
    best_val_auroc = 0.0

    for epoch in range(config['max_epochs']):
        model.train()
        train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['max_epochs']}")

        for batch in progress_bar:
            accs, seqs, labels, features, mask = batch
            batch_features = {}
            for key in ['prottrans', 'pssm', 'hhm', 'ss', 'rsa']:
                batch_features[key] = torch.stack([f[key] for f in features], dim=0).to(device)
            labels = labels.to(device).float()
            mask = mask.to(device)

            optimizer.zero_grad()
            with autocast(enabled=torch.cuda.is_available()):
                logits = model(batch_features, mask)
                loss = focal_loss(logits[mask], labels[mask])

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        train_loss /= len(train_loader)
        val_auroc, val_auprc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val AUROC={val_auroc:.4f}, Val AUPRC={val_auprc:.4f}")

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            torch.save(model.state_dict(), config['save_path'])
            print(f"Model saved to {config['save_path']}")

        early_stopping(val_auroc)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

    return best_val_auroc

if __name__ == "__main__":
    # Load dataset
    with open("dataset.pkl", "rb") as f:
        data = pickle.load(f)

    train_proteins = (
        data["my_disordered_train_pos_dataset"] +
        data["my_disordered_train_neg_dataset"] +
        data["my_structural_train_pos_dataset"] +
        data["my_structural_train_neg_dataset"]
    )
    val_proteins = (
        data["my_disordered_valid_pos_dataset"] +
        data["my_disordered_valid_neg_dataset"] +
        data["my_structural_valid_pos_dataset"] +
        data["my_structural_valid_neg_dataset"]
    )

    train_dataset = CustomDatasetByProtein(train_proteins, feature_enum=["prottrans", "pssm", "hhm", "ss", "rsa"])
    val_dataset = CustomDatasetByProtein(val_proteins, feature_enum=["prottrans", "pssm", "hhm", "ss", "rsa"])

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)

    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ProteinLipidBinder(hidden_dim=512, num_heads=8, num_layers=6, dropout=0.2).to(device)

    # Training configuration
    config = {
        'lr': 5e-5,
        'weight_decay': 5e-6,
        'max_epochs': 100,
        'save_path': 'best_model.pth'
    }

    # Train
    best_auroc = train(model, train_loader, val_loader, device, config)
    print(f"Training completed. Best validation AUROC: {best_auroc:.4f}")
