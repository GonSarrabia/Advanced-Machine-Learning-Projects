# config.py

# ==== GMM parameters ====
NUM_GAUSSIANS = 5
DIM = 2
MEANS = [[0.0, 0.0], [5.0, 5.0], [-5.0, 5.0], [5.0, -5.0], [-5.0, -5.0]]
STDS = [0.5, 1., 1., 1., 1.]
RATIOS = [0.002, 0.2495, 0.2495, 0.2495, 0.2495]
DEVICE = "cpu"  # or "cuda" if available

# ==== Training parameters ====
LEARNING_RATE = 1e-2
BATCH_SIZE = 3
EPOCHS_PER_UPDATE = 100
NUM_UPDATES = 20
CLIP_EPSILON = 0.2

# ==== Evaluation ====
SAMPLE_SIZE = 2000  # Number of samples for plots
# PLOT_UPDATES = [0, 4, 8, 10, 12, 16, 20]  # for 5.3 & 5.4
PLOT_UPDATES = [4, 8, 10, 12, 16, 19]  # for 5.3 & 5.4
PLOT_UPDATES_NO_PPO = [5, 10]  # for 5.5

# ==== Reward shaping ====
REWARD_SHIFT = 3  # for 5.6 (+3 to all rewards)

# ==== File paths ====
GMM_CHECKPOINT_PATH = "gmm_model.pth"
OUTPUT_DIR = "outputs/"
