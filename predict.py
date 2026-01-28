#!/usr/bin/env python
# coding: utf-8

import torch
import torch.nn as nn
import numpy as np
import pickle
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, confusion_matrix, matthews_corrcoef

from model import ProteinLipidBinder
from dataset import CustomDatasetByProtein, collate_fn

def predict(model, loader, device, threshold=0.5):
    model.eval()
    sigmoid = nn.Sigmoid()
    all_preds = []
    all_labels = []
    all_accs = []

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
            all_accs.extend(accs)

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    # Calculate metrics
    auroc = roc_auc_score(all_labels, all_preds)
    precisions, recalls, _ = precision_recall_curve(all_labels, all_preds)
    auprc = auc(recalls, precisions)

    # Binary predictions
    binary_preds = (all_preds >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(all_labels, binary_preds, labels=[0,1]).ravel()

    metrics = {
        'auroc': auroc,
        'auprc': auprc,
        'accuracy': (tp + tn) / (tp + tn + fp + fn),
        'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'mcc': matthews_corrcoef(all_labels, binary_preds)
    }

    return all_preds, all_labels, metrics

if __name__ == "__main__":
    # Load test dataset
    with open("dataset.pkl", "rb") as f:
        data = pickle.load(f)

    test_proteins = (
        data["my_disordered_test_pos_dataset"] +
        data["my_disordered_test_neg_dataset"] +
        data["my_structural_test_pos_dataset"] +
        data["my_structural_test_neg_dataset"]
    )

    test_dataset = CustomDatasetByProtein(test_proteins, feature_enum=["prottrans", "pssm", "hhm", "ss", "rsa"])
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)

    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ProteinLipidBinder(hidden_dim=512, num_heads=8, num_layers=6, dropout=0.2).to(device)
    model.load_state_dict(torch.load('best_model.pth', map_location=device))

    # Predict
    predictions, labels, metrics = predict(model, test_loader, device, threshold=0.5)

    # Print results
    print("Test Set Performance:")
    print(f"  AUROC: {metrics['auroc']:.4f}")
    print(f"  AUPRC: {metrics['auprc']:.4f}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  Specificity: {metrics['specificity']:.4f}")
    print(f"  MCC: {metrics['mcc']:.4f}")
