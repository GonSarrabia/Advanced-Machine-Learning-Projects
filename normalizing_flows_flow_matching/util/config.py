# ====================
# Data
# ====================
N_DATA_POINTS = 250000
INPUT_DIM = 2

# ====================
# Normalizing Flow Model Architecture
# ====================
N_FLOW_LAYERS = 15
N_PERMUTATIONS = 14
NF_N_HIDDEN_LAYERS = 5
HIDDEN_DIM = 8

# ====================
# Training Hyperparameters
# ====================
LEARNING_RATE = 1e-3
BATCH_SIZE = 128
EPOCHS = 20
DEBUG_EPOCHS = 7

# ====================
# Sampling and Evaluation
# ====================
N_SAMPLE_VISUALIZATION = 1000
N_SAMPLE_TRAJECTORIES = 10
Q5_N_INSIDE_POINTS = 3
Q5_N_OUTSIDE_POINTS = 2
RANDOM_SEEDS = [0, 42, 123]

# ====================
# Misc
# ====================
DEVICE = 'cpu'
Q3_LAYER_INDICES_TO_PLOT = {5, 10, 15, 20, 29}


# ====================
# Flow Matching Model Architecture
# ====================
FM_HIDDEN_DIM = 64
FM_N_HIDDEN_LAYERS = 5
FM_DT = 1 / 1000

FM_TIMESTEPS_TO_PLOT = [0.0, 0.2, 0.4, 0.6, 0.8, 1]  # For Q2
FM_Q4_DT_VARIANTS = [0.002, 0.02, 0.05, 0.1, 0.2]     # For Q4
