import pandas as pd 
from PIL import Image
from sklearn.model_selection import KFold
import os
import random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

root_pth = 'xxx'
image_base_pth = root_pth + '/dataset/'
# /home/lei/OWL/code/MemeAgent/dataset
data_base_path = root_pth + '/code/res_all/'
Hat_img_base_pth = image_base_pth + 'FHM-v1/data/img/'
MET_img_base_pth = image_base_pth + 'MET-Meme/data/v2/Eimages/Eimages/Eimages/'

df_hat = pd.read_csv(data_base_path + '/HatReD_WOAH5_sampled/manager-gpt-4o-mini-all.csv')
df_hat['source'] = 'HatReD'
df_met = pd.read_csv(data_base_path + '/MET-Meme_sampled/manager-gpt-4o-mini-all.csv')
df_met['source'] = 'MET-Meme'
df_all = pd.concat([df_hat, df_met], ignore_index=True).reset_index(drop=True)

def k_fold_split(df, n_splits=3, random_state=42, output_dir = data_base_path+'/ft/'):
    # shuffle the dataframe
    df = shuffle(df, random_state=random_state)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for fold_index, (train_index, test_index) in enumerate(kf.split(df)):
        print(f"Fold {fold_index}")
        train_set = df.iloc[train_index]
        test_set = df.iloc[test_index]
        # save the train and test sets to CSV files with kf index
        if not os.path.exists(output_dir+f'fold_{fold_index}'):
            os.makedirs(output_dir+f'fold_{fold_index}')
        
        train_set.to_csv(output_dir+f'fold_{fold_index}' + '/train.csv', index=False)
        test_set.to_csv(output_dir+f'fold_{fold_index}' + '/test.csv', index=False)
        print(fold_index, train_set.shape, test_set.shape)
        
k_fold_split(df_all, n_splits=3, random_state=42)
