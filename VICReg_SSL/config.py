# config.py

# ============== Dataset & Paths ==============
BATCH_SIZE = 256
NUM_WORKERS = 4

# ============== Model Architecture ==============
ENCODER_DIM = 128
PROJECTION_DIM = 512

# ============== VICReg Loss Hyperparameters ==============
LAMBDA_INVARIANCE = 25.0
MU_VARIANCE = 25.0
NU_COVARIANCE = 1.0
LOSS_PARAMETERS = [LAMBDA_INVARIANCE, MU_VARIANCE, NU_COVARIANCE]

GAMMA_STD_THRESHOLD = 1.0
EPSILON_STD = 1e-4

# ============== Training ==============
NUM_EPOCHS = 30  # recommended: ≥ 30
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-6
BETAS = (0.9, 0.999)

# ============== File Paths (optional, editable) ==============
# CHECKPOINT_DIR = "../Outputs/Checkpoints"
# PLOTS_DIR = "../Outputs/Plots"

CHECKPOINT_DIR = "/content/drive/MyDrive/AML_EX3/Checkpoints/"
PLOTS_DIR = "/content/drive/MyDrive/AML_EX3/plots/"
CSV_DIR = "/content/drive/MyDrive/AML_EX3/csv/"


CIFAR10_ROOT = "/CIFAR10"
MNIST_ROOT = "/MNIST"

