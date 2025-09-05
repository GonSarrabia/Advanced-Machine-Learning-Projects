import torch
import torchvision.transforms as transforms
import torchvision
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from config import LATENT_DIMENSION, STD_P
import random

class DatasetLoader:
    def __init__(self, train_size=20000, batch_size=64, shuffle=True):
        self.train_size = train_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        self.train_dataset = None
        self.test_dataset = None
        self.train_loader = None
        self.test_loader = None
        self.index_mapping = None
        self.original_indices = None

        self.load_datasets()

    def load_datasets(self):
        self._load_train_dataset()
        self._create_index_mapping()
        self._load_test_dataset()

    def _load_train_dataset(self):
        full_train = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=self.transform)
        train_targets = full_train.targets
        train_idx, _ = train_test_split(range(len(train_targets)), train_size=self.train_size, stratify=train_targets)
        self.train_dataset = torch.utils.data.Subset(full_train, train_idx)
        self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=self.shuffle)

    def _create_index_mapping(self):
        self.original_indices = self.train_dataset.indices
        self.index_mapping = {orig_idx: i for i, orig_idx in enumerate(self.original_indices)}

    def _load_test_dataset(self):
        self.test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=self.transform)
        self.test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False)

    def get_loaders(self):
        return self.train_loader, self.train_dataset, self.test_loader, self.test_dataset

    def get_indices_mapping(self):
        return self.index_mapping, self.original_indices




def get_example_batch_per_class(dataset, n_per_class=1):
    images = []
    indices = []
    for digit in range(10):
        count = 0
        for i, (img, label) in enumerate(dataset):
            if label == digit and count < n_per_class:
                images.append(img)
                if isinstance(dataset, torch.utils.data.Subset):
                    indices.append(dataset.indices[i])  # global index
                else:
                    indices.append(i)
                count += 1
            if count == n_per_class:
                break
    return torch.stack(images), indices

