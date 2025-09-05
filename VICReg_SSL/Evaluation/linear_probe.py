import torch
import torch.nn as nn
import config as C
from Models.models import LinearProbe
from Utils.utils import RepresentationBank
from torch.utils.data import DataLoader, TensorDataset
from Utils.getters import get_optimizer_single


def train_linear_probe(classifier, train_features, train_labels, device):
    classifier.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer_single(classifier)

    dataset = TensorDataset(train_features, train_labels)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    for epoch in range(C.NUM_EPOCHS):
        epoch_loss = 0.0
        correct = 0
        total = 0

        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            pred = classifier(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * x.size(0)

            _, predicted = torch.max(pred, dim=1)
            correct += (predicted == y).sum().item()
            total += y.size(0)

        avg_loss = epoch_loss / len(dataset)
        accuracy = correct / total * 100
        print(f"Epoch {epoch + 1}/{C.NUM_EPOCHS} | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.2f}%")


def evaluate_accuracy(classifier, test_features, test_labels, device):
    classifier.eval()
    with torch.no_grad():
        logits = classifier(test_features.to(device))
        preds = logits.argmax(dim=1).cpu()
        acc = (preds == test_labels).float().mean()

    return acc.item()


def run_linear_probing_from_encoder(encoder_name, device, description="Default"):
    rep_bank = RepresentationBank()

    train_feats, train_labels = rep_bank.representations[f"{encoder_name}_train"]
    test_feats, test_labels = rep_bank.representations[f"{encoder_name}_test"]

    classifier = LinearProbe().to(device)
    train_linear_probe(classifier, train_feats, train_labels, device)
    acc = evaluate_accuracy(classifier, test_feats, test_labels, device)

    print(f"[{description}] Linear Probing Accuracy: {acc * 100:.2f}%")
    return acc
