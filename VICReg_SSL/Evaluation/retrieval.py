import torch
import random


def select_class_representatives(labels, num_classes=10):
    chosen = {}
    indices = list(range(len(labels)))
    random.shuffle(indices)

    for idx in indices:
        label = labels[idx].item()
        if label not in chosen:
            chosen[label] = idx
        if len(chosen) == num_classes:
            break

    return [chosen[i] for i in range(num_classes)]


def get_nearest_and_farthest_neighbors(representations, query_index, k=5):
    query = representations[query_index].unsqueeze(0)
    distances = torch.norm(representations - query, dim=1)

    sorted_indices = torch.argsort(distances)
    nearest = [i.item() for i in sorted_indices[1:k + 1]]
    farthest = [i.item() for i in torch.argsort(distances, descending=True)[:k]]
    return nearest, farthest
