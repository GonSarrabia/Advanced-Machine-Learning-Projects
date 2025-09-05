import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.distributions import Uniform, MultivariateNormal, Categorical


# region: Conditional Helpers

def generate_points_on_ring(center, radius, thickness, num_points):
    points = []
    while len(points) < num_points:
        r = np.random.uniform(radius - thickness / 2, radius + thickness / 2)
        theta = np.random.uniform(0, 2 * np.pi)
        x = center[0] + r * np.cos(theta)
        y = center[1] + r * np.sin(theta)
        points.append((x, y))
    return points


def sample_olympic_rings(num_points_per_ring, ring_thickness=0.1):
    centers = [(0, 0), (2, 0), (4, 0), (1, -1), (3, -1)]
    colors = ['blue', 'black', 'red', 'yellow', 'green']
    radius = 1
    all_points = []
    all_labels = []

    for center, color in zip(centers, colors):
        points = generate_points_on_ring(center, radius, ring_thickness, num_points_per_ring)
        labels = [color] * num_points_per_ring
        all_points.extend(points)
        all_labels.extend(labels)

    return all_points, all_labels


# endregion: Conditional Helpers

# region: Unconditional Helpers

def point_in_ring(x, y, center, radius, thickness):
    distance = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    return radius - thickness / 2 <= distance <= radius + thickness / 2


#
def generate_points_on_rings__unconditional(centers, radius, thickness, num_points):
    points = []
    count = 0
    while count < num_points:
        x = np.random.uniform(-1, 5)
        y = np.random.uniform(-2, 1)
        in_any_ring = False
        for center in centers:
            if point_in_ring(x, y, center, radius, thickness):
                in_any_ring = True
                break
        if in_any_ring:
            points.append((x, y))
            count += 1
    return points


# endregion: Unconditional Helpers


def create_olympic_rings(n_points, ring_thickness=0.25, verbose=True):
    num_points_per_ring = n_points // 5
    sampled_points, labels = sample_olympic_rings(num_points_per_ring, ring_thickness)

    # Plotting the points
    if verbose:
        x, y = zip(*sampled_points)
        colors = labels
        if len(sampled_points) > 10000:
            rand_idx = np.random.choice(len(sampled_points), 10000, replace=False)
            plt.scatter(np.array(x)[rand_idx], np.array(y)[rand_idx], s=1, c=np.array(colors)[rand_idx])
        else:
            plt.scatter(x, y, s=1, c=colors)
        plt.gca().set_aspect('equal', adjustable='box')
        plt.title('Numpy Sampled Olympic Rings')
        plt.show()

    sampled_points = np.asarray(sampled_points)
    # transform labels from strings to ints
    label_to_int = {k: v for v, k in enumerate(np.unique(labels))}
    int_to_label = {v: k for k, v in label_to_int.items()}
    labels = np.array([label_to_int[label] for label in labels])

    sampled_points = np.asarray(sampled_points)
    # normalize util
    sampled_points = (sampled_points - np.mean(sampled_points, axis=0)) / np.std(sampled_points, axis=0)

    return sampled_points, labels, int_to_label


def create_unconditional_olympic_rings(n_points, ring_thickness=0.25, verbose=True):
    centers = [(0, 0), (2, 0), (4, 0), (1, -1), (3, -1)]
    radius = 1
    data = generate_points_on_rings__unconditional(centers, radius, ring_thickness, n_points)
    if verbose:
        x, y = zip(*data)
        if len(data) > 10000:
            rand_idx = np.random.choice(len(data), 10000, replace=False)
            plt.scatter(np.array(x)[rand_idx], np.array(y)[rand_idx], s=1)
        else:
            plt.scatter(x, y, s=1)
        plt.gca().set_aspect('equal', adjustable='box')
        plt.title('Numpy Sampled Olympic Rings')
        # plt.show()
    data = np.asarray(data)
    # normalize util
    data = (data - np.mean(data, axis=0)) / np.std(data, axis=0)
    return data


########################################################################################################################



def prepare_dataloader(n_points: int, batch_size: int,conditional=False):
    if conditional:
        points, labels, int_to_label = create_olympic_rings(n_points, verbose=False)
        x_tensor = torch.tensor(points, dtype=torch.float32)
        y_tensor = torch.tensor(labels, dtype=torch.long)
        dataset = TensorDataset(x_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        return loader, points, labels, int_to_label
    else:
        data = create_unconditional_olympic_rings(n_points)
        data_tensor = torch.tensor(data, dtype=torch.float32)
        train_loader = DataLoader(TensorDataset(data_tensor), batch_size=batch_size, shuffle=True)
        return train_loader

def generate_points_unconditional_for_Q5(centers=None, radius=1, num_points_inside=3, num_points_outside=2, thickness=0.25):
    centers = [(0, 0), (2, 0), (4, 0), (1, -1), (3, -1)]
    points_in_rings = []
    points_outside_rings = []

    while len(points_in_rings) < num_points_inside or len(points_outside_rings) < num_points_outside:
        x = np.random.uniform(-1, 5)
        y = np.random.uniform(-2, 1)
        in_any_ring = False
        for center in centers:
            if point_in_ring(x, y, center, radius, thickness):
                in_any_ring = True
                break

        if in_any_ring and len(points_in_rings) < num_points_inside:
            points_in_rings.append((x, y))
        elif not in_any_ring and len(points_outside_rings) < num_points_outside:
            points_outside_rings.append((x, y))

    labels = ['inside'] * len(points_in_rings) + ['outside'] * len(points_outside_rings)

    return points_in_rings + points_outside_rings,labels

######################################
def select_one_point_per_class(points, labels, n_classes=5):
    selected_points = []
    selected_labels = []
    seen = set()

    for point, label in zip(points, labels):
        if label not in seen:
            selected_points.append(point)
            selected_labels.append(label)
            seen.add(label)

        if len(seen) == n_classes:
            break

    x_tensor = torch.tensor(np.array(selected_points), dtype=torch.float32)
    y_tensor = torch.tensor(selected_labels, dtype=torch.long)
    return x_tensor, y_tensor




def sample_from_distribution(n_samples, input_dim, dist_type, device='cpu', num_classes=None):
    if dist_type == "Normal":
        mean = torch.zeros(input_dim, device=device)
        cov = torch.eye(input_dim, device=device)
        dist = MultivariateNormal(mean, cov)
        return dist.sample((n_samples,))

    elif dist_type == "Uniform":
        dist = Uniform(0.0, 1.0)
        return dist.sample((n_samples, input_dim)).to(device)

    elif dist_type == "Categorical":
        if num_classes is None:
            raise ValueError("num_classes must be provided for Categorical distribution")
        probs = torch.ones(num_classes, device=device) / num_classes
        dist = Categorical(probs)
        return dist.sample((n_samples,))  # returns indices

    else:
        raise ValueError(f"Unsupported distribution type: {dist_type}")