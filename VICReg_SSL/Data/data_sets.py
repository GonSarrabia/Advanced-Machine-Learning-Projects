from torch.utils.data import Dataset
import numpy as np


class ImageDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.transform = transform
        self.labels = labels

    def __getitem__(self, index):
        image = self.images[index]
        return (self.transform(image), self.transform(image)), self.labels[index]

    def __len__(self):
        return len(self.images)


class TestingDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.transform = transform
        self.labels = labels

    def __getitem__(self, index):
        image = self.images[index]
        return self.transform(image), self.labels[index]

    def __len__(self):
        return len(self.images)


class NearestNeighborsImages(Dataset):
    def __init__(self, images, neighbor_map, transform):
        self.images = images
        self.neighbor_map = neighbor_map
        self.transform = transform

    def __getitem__(self, idx):
        img_i = self.images[idx]
        j = int(np.random.choice(self.neighbor_map[idx]))
        img_j = self.images[j]
        # return (img_i, img_j), True
        img_i = self.transform(img_i)
        img_j = self.transform(img_j)
        return (img_i, img_j), True

    def __len__(self):
        return len(self.images)
