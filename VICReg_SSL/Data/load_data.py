from torch.utils.data import DataLoader,ConcatDataset
from torchvision.datasets import CIFAR10
from torchvision.datasets import MNIST
from Transforms.augmentations import train_transform, test_transform

from Data.data_sets import *
from torchvision import transforms

# ------------------------------------------------------------------
# Internal utility so we download / read CIFAR-10 only once.
# ------------------------------------------------------------------
def load_raw_cifar(root):
    train_raw = CIFAR10(root=root, train=True,  download=True)
    test_raw = CIFAR10(root=root, train=False, download=True)
    class_names = train_raw.classes

    return train_raw, test_raw, class_names

# ================================================================
# 1. Self-supervised loaders (two random views of the SAME image)
# ================================================================
def get_ssl_loaders(train_raw, test_raw, batch_size: int, num_workers: int = 4):
    """
    Returns
    -------
    train_loader  : two-view ImageDataset   (shuffle = True)
    test_loader   : two-view ImageDataset   (shuffle = False)
    """

    train_set = ImageDataset(train_raw.data, train_raw.targets,
                             transform=train_transform)
    test_set = ImageDataset(test_raw.data, test_raw.targets,
                            transform=train_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)

    test_loader = DataLoader(test_set, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)

    return train_loader, test_loader


# ================================================================
# 2. Down-stream loaders (single view + label, no heavy augments)
# ================================================================
def get_downstream_loaders(train_raw, test_raw, batch_size, num_workers, shuffle_train=False):
    train_ds = TestingDataset(train_raw.data, train_raw.targets,
                              transform=test_transform)
    test_ds = TestingDataset(test_raw.data, test_raw.targets,
                             transform=test_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=shuffle_train, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)

    return train_loader, test_loader


def neighbor_loader_from_map(images_np, neighbor_map, batch_size, num_workers):
    nn_dataset = NearestNeighborsImages(images_np, neighbor_map, transform=train_transform)

    return DataLoader(nn_dataset, batch_size=batch_size,
                      shuffle=True, num_workers=num_workers)


# ================================================================
# 3.  Anomaly-detection loaders: CIFAR-10  (train)  +  CIFAR-10∪MNIST (test)
# ================================================================

def get_cifar10_mnist_loaders(train_raw_cifar,
                              test_raw_cifar,
                              root_mnist,
                              batch_size: int,
                              num_workers: int = 4):

    # ---------- shared (CIFAR) statistics ----------
    cifar_mean = (0.4914, 0.4822, 0.4465)
    cifar_std  = (0.2470, 0.2435, 0.2616)

    test_tf_cifar = test_transform                    # already ToPIL → ToTensor → Normalize
    test_tf_mnist = transforms.Compose([
        transforms.ToPILImage(),                      # raw MNIST tensor → PIL
        transforms.Grayscale(3),                      # 1-ch → 3-ch
        transforms.Resize(32),                        # 28×28 → 32×32
        transforms.ToTensor(),
        transforms.Normalize(cifar_mean, cifar_std)
    ])

    # ---------- wrap each dataset with existing TestingDataset ----------
    cifar_train_ds = TestingDataset(train_raw_cifar.data,
                                    np.zeros(len(train_raw_cifar), dtype=np.int64),
                                    transform=test_tf_cifar)

    cifar_test_ds  = TestingDataset(test_raw_cifar.data,
                                    np.zeros(len(test_raw_cifar), dtype=np.int64),
                                    transform=test_tf_cifar)

    mnist_raw      = MNIST(root=root_mnist, train=False, download=True)
    mnist_test_ds  = TestingDataset(mnist_raw.data.numpy(),   # tensor → ndarray
                                    np.ones(len(mnist_raw), dtype=np.int64),
                                    transform=test_tf_mnist)

    # ---------- loaders ----------

    train_loader = DataLoader(cifar_train_ds,
                              batch_size=batch_size,
                              shuffle=False,           # order doesn’t matter for kNN fitting
                              num_workers=num_workers)

    test_loader  = DataLoader(ConcatDataset([cifar_test_ds, mnist_test_ds]),
                              batch_size=batch_size,
                              shuffle=False,           # *all CIFAR* then *all MNIST*
                              num_workers=num_workers,
                              pin_memory=True)

    return train_loader, test_loader
