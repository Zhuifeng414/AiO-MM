import yaml
with open('your_root_path/utils/config.yaml', 'r') as f:
    config = yaml.safe_load(f)
    
import sys 
import time
sys.path.append(config['aio_llama_path'])
from args_exp import init_exp_args

args = init_exp_args()
print("Arguments: %s", args)

import os
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
import gc
import torch
import pandas as pd
from pre_dataset import get_train_dataset_ready
from ft_llama import FT_llama

if __name__ == "__main__":
    data_path = config['data_base_pth'] + 'data_split/'
    fold_index = args.fold_index

    df_train = pd.read_csv(data_path + '/fold_{}/train.csv'.format(fold_index))

    task_name=args.task_name
    train_set = get_train_dataset_ready(df_train, task_name=task_name)
    
    print('train_set size: ', len(train_set))
    output_dir = data_path + '/fold_{}/{}/'.format(fold_index, task_name)

    FT_LLaMA = FT_llama()
    FT_LLaMA.train_with_lora(train_set, output_dir=output_dir)
    print('Training finished!')

