from gmm import GMM
from train.train_reinforce import run_training_loop
import config as C
from utils.gmm_utils import init_fresh_gmm


def question_5_3():
    model, data = init_fresh_gmm()
    prob_log, std_log, reward_log = run_training_loop(model, C.NUM_UPDATES, True, True, "q5_3")
    return prob_log, std_log, reward_log
