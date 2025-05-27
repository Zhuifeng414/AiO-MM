import argparse

def init_exp_args():
    parser = argparse.ArgumentParser(allow_abbrev=False)

    parser.add_argument(
        "--gpu_id",
        type=str,
        #required=True,
        default='0',
        choices=['0', '1', '2'],
        help="GPU ID to use.",
    )

    parser.add_argument(
        "--fold_index",
        type=str,
        default="0",
        choices=['0', '1', '2'],
        help="Fold index for dataset",
    )

    parser.add_argument(
        "--task_name",
        type=str,
        default='Figurative',
        choices=['Figurative', 'Planner', 'Experts', 'Orchestrator'],
        help="Task name for finetuning",
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=5001,
        help="port for flask server",
    )
    
    parser.add_argument(
        "--predict_mode",
        type=str,
        default='agent',
        choices=['agent', 'team'],
        help="predict mode for agents framework",
    )

    args = parser.parse_args()

    #print("Arguments: %s", args)

    return args
