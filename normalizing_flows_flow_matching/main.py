from normalizing_flow.part_one_nf import main as main_part_one
from flow_matching.part_two_fm import main as main_part_two
from util.create_data import generate_points_unconditional_for_Q5

if __name__ == "__main__":
    samples, labels = generate_points_unconditional_for_Q5()
    main_part_one(samples, labels)
    main_part_two(samples, labels)