#!/usr/bin/env python
# coding: utf-8

import torch
import torch.nn as nn
import numpy as np
import pickle
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, confusion_matrix, matthews_corrcoef, roc_curve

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

def select_threshold_for_specificity(labels, predictions, target_specificity=0.9):
    """Select the lowest threshold that maximizes recall while meeting target specificity."""
    labels = np.asarray(labels).astype(int)
    predictions = np.asarray(predictions)

    if not 0.0 <= target_specificity <= 1.0:
        raise ValueError("target_specificity must be between 0 and 1")
    if np.unique(labels).size != 2:
        raise ValueError("Validation labels must contain both positive and negative residues")

    false_positive_rates, true_positive_rates, thresholds = roc_curve(
        labels,
        predictions,
        drop_intermediate=False,
    )
    specificities = 1.0 - false_positive_rates
    eligible_indices = np.flatnonzero(specificities >= target_specificity)

    if eligible_indices.size == 0:
        raise ValueError("No validation threshold meets the target specificity")

    best_recall = true_positive_rates[eligible_indices].max()
    best_recall_indices = eligible_indices[true_positive_rates[eligible_indices] == best_recall]
    best_index = best_recall_indices[np.argmin(specificities[best_recall_indices])]

    return (
        float(thresholds[best_index]),
        float(specificities[best_index]),
        float(true_positive_rates[best_index]),
    )

if __name__ == "__main__":
    target_specificity = 0.9

    # Load validation and test datasets
    with open("dataset.pkl", "rb") as f:
        data = pickle.load(f)

    val_proteins = (
        data["my_disordered_valid_pos_dataset"] +
        data["my_disordered_valid_neg_dataset"] +
        data["my_structural_valid_pos_dataset"] +
        data["my_structural_valid_neg_dataset"]
    )
    test_proteins = (
        data["my_disordered_test_pos_dataset"] +
        data["my_disordered_test_neg_dataset"] +
        data["my_structural_test_pos_dataset"] +
        data["my_structural_test_neg_dataset"]
    )

    val_dataset = CustomDatasetByProtein(val_proteins, feature_enum=["prottrans", "pssm", "hhm", "ss", "rsa"])
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)
    test_dataset = CustomDatasetByProtein(test_proteins, feature_enum=["prottrans", "pssm", "hhm", "ss", "rsa"])
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)

    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ProteinLipidBinder(hidden_dim=512, num_heads=8, num_layers=6, dropout=0.2).to(device)
    model.load_state_dict(torch.load('best_model.pth', map_location=device))

    # Select a threshold on validation residues, then apply it to the test set.
    val_predictions, val_labels, _ = predict(model, val_loader, device)
    threshold, val_specificity, val_recall = select_threshold_for_specificity(
        val_labels,
        val_predictions,
        target_specificity=target_specificity,
    )
    print(f"Validation-selected threshold: {threshold:.6f}")
    print(f"Validation specificity at threshold: {val_specificity:.4f}")
    print(f"Validation recall at threshold: {val_recall:.4f}")

    predictions, labels, metrics = predict(model, test_loader, device, threshold=threshold)

    # Print results
    print(f"Test Set Performance (validation-selected threshold={threshold:.6f}):")
    print(f"  AUROC: {metrics['auroc']:.4f}")
    print(f"  AUPRC: {metrics['auprc']:.4f}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  Specificity: {metrics['specificity']:.4f}")
    print(f"  MCC: {metrics['mcc']:.4f}")
