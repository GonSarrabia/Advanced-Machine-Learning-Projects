from gmm import single_mode_reward
from utils.gmm_utils import init_fresh_gmm

def quastion_5_2():
    model, data = init_fresh_gmm()
    samples = model.sample(100)
    rewards = single_mode_reward(samples)
    num_positive = (rewards > 0).sum().item()
    print(f"Number of positive-reward samples: {num_positive} out of 100")


if __name__ == '__main__':
    quastion_5_2()


