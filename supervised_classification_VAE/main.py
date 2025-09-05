from torch import nn
import torch.nn.functional as F
from amortized import VAETrainer
from utils import DatasetLoader
from LogProbEvaluator import Q4Evaluator
from graphs import VAEVisualizer
from config import *
from LatentOptimizationTrainer import LatentOptimizationTrainer
from model import ConvVAE


if __name__ == '__main__':
    vae_model = ConvVAE()
    VAE_dataloader = DatasetLoader(TRAIN_SIZE, BATCH_SIZE, shuffle=True)
    visualizer = VAEVisualizer(run_name="vae_results")


    # For Q1 + Q2 (Amortized VAE)
    trainer = VAETrainer(vae_model, VAE_dataloader, visualizer)
    losses = trainer.train()
    visualizer.plot_train_loss(losses)

    visualizer = VAEVisualizer(run_name="LO1_results")

    # # For Q3 (Latent Optimization)
    model = ConvVAE()
    dataloader = DatasetLoader(TRAIN_SIZE, BATCH_SIZE, shuffle=False)
    index_mapping, original_indices = dataloader.get_indices_mapping()
    trainer = LatentOptimizationTrainer(model, dataloader, visualizer)
    train_losses, train_samples,test_samples = trainer.train()
    visualizer.plot_train_loss(losses)

    #Q4 log(p(x))
    evaluator = Q4Evaluator(vae_model, visualizer)
    evaluator.plot_random_logpx_samples(train_samples, test_samples)
    digit_logpx_train, digit_logpx_test = evaluator.compute_and_print_logpx_stats(train_samples,
                                                                                  test_samples)
