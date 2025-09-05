from flow_matching.part_two_unconditional import main as main_unconditional
from flow_matching.part_two_conditional import main as main_conditional

def main(samples, labels):
    main_unconditional(samples, labels)
    main_conditional()