import argparse

def init_args_agents():
    parser = argparse.ArgumentParser(allow_abbrev=False)

    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        default='qwen2.5-vl-7b-instruct',
        choices=['gpt-4o-2024-11-20', 
                 'gpt-4o-mini', 
                 'qwen2.5-vl-7b-instruct', 
                 'qwen2.5-vl-72b-instruct', 
                 'qwen-vl-max',
                 'Llama-3.2-11B-Vision-Instruct',
                 'Qwen2.5-VL-7B-Instruct_local',
                 'ft-llama',
                 'llava'],
        help="MLLM foundation model name.",
    )

    parser.add_argument(
        "--dataset_name",
        type=str,
        default="MET-Meme_sampled",
        choices=['HatReD_WOAH5_sampled', 'MET-Meme_sampled'],
        help="Dataset name.",
    )

    parser.add_argument(
        "--mode",
        type=str,
        default='debug',
        choices=['debug', 'test', 'all'],
        help="Mode for running the code.",
    )
    
    parser.add_argument(
        "--data_range",
        type=str,
        default='',
        choices=['first', 'last', ''],
        help="Mode for running the code.",
    )
    
    parser.add_argument(
        "--server_port",
        type=str,
        default='46730',
        help="Mode for running the code.",
    )
    
    parser.add_argument(
        "--exp_name",
        type=str,
        default='whole_exp',
        choices=['wo_figurative', 'wo_planner', 'whole_exp', 'manager_exp', 'wo_planner_and_expertize', 'wo_expertize', 'wo_figurative_pass'],
        help="Mode for running the code.",
    )
    
    parser.add_argument(
        "--start_index",
        type=int,
        default=0,
        help="start_index of input data",
    )
    
    # exp_name

    args = parser.parse_args()

    #print("Arguments: %s", args)

    return args
