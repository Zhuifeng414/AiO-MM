import sys 
sys.path.append('../utils')
import time 
import pandas as pd 
from MemeAgent import * 
from args_utils import *

root_pth = 'xxx'
sample_base_pth = root_pth + 'sample_all/'
res_base_pth = root_pth + 'code/res_all/'
dataset_base_pth = root_pth + 'dataset/'

#model_name = 'qwen2.5-vl-72b-instruct'
#dataset_name = 'HatReD_WOAH5_sampled'
#dataset_name = 'MET-Meme_sampled'
#mode = 'debug'

def run_agents(args):
    model_name = args.model_name
    dataset_name = args.dataset_name
    mode = args.mode
    data_range = args.data_range
    server_port = args.server_port
    print("Arguments: %s", args)
    
    if dataset_name == 'MET-Meme_sampled':
        img_base_pth = dataset_base_pth + 'MET-Meme/data/v2/Eimages/Eimages/Eimages/'
        df_input = pd.read_csv(sample_base_pth + dataset_name + '.csv')
        image_info_col = 'file_name'
    elif dataset_name == 'HatReD_WOAH5_sampled':
        img_base_pth = dataset_base_pth + 'FHM-v1/data/img/'
        df_input = pd.read_csv(sample_base_pth + dataset_name + '.csv')
        image_info_col = 'img'
        
    if data_range == 'first':
        df_input = df_input.iloc[:len(df_input) // 2]
        print('process first half df input: ', df_input.shape)
    elif data_range == 'last':
        df_input = df_input.iloc[len(df_input) // 2:]
        print('process last half df input: ', df_input.shape)
    else:
        print('process all df input: ', df_input.shape)
        
    if mode == 'debug':
        sample_size = 3
    elif mode == 'all':
        sample_size = df_input.shape[0]
    elif mode == 'test':
        sample_size = max(100, df_input.shape[0])
    else:
        print('mode error! now the value is: ', mode)
        
    res = []
    for index in range(sample_size):
        time_start = time.time()
        # print time
        print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), 'now processing index: ', index)
        image_info = df_input.iloc[index][image_info_col]
        image_pth = img_base_pth + image_info
        meme_text = df_input.iloc[index]['text']
        try:
            #print('meme_agent port: ', server_port)
            if args.exp_name == 'whole_exp':
                agents_outputs = MemeAgent(model_name, image_pth, meme_text=meme_text, server_port=server_port)
            elif args.exp_name == 'wo_figurative':
                agents_outputs = MemeAgent_wo_figurative(model_name, image_pth, meme_text=meme_text, server_port=server_port)
            elif args.exp_name == 'wo_planner':
                agents_outputs = MemeAgent_wo_planner(model_name, image_pth, meme_text=meme_text, server_port=server_port)
            elif args.exp_name == 'wo_planner_and_expertize':
                agents_outputs = MemeAgent_wo_planner_and_expertize(model_name, image_pth, meme_text=meme_text, server_port=server_port)
            elif args.exp_name == 'wo_expertize':
                agents_outputs = MemeAgent_wo_expertize(model_name, image_pth, meme_text=meme_text, server_port=server_port)
            elif args.exp_name == 'wo_figurative_pass':
                agents_outputs = MemeAgent_wo_figurative_pass(model_name, image_pth, meme_text=meme_text, server_port=server_port)
            else:
                print('exp name error! now the value is: ', args.exp_name)
                return
            figurative_agent_output = agents_outputs[0]
            planner_agent_output = agents_outputs[1]
            orchestrator_agent_output = agents_outputs[-1]
            expertize_agent_outputs = [agents_outputs[2:-1]]
            res.append([index, image_info, meme_text, figurative_agent_output, planner_agent_output, orchestrator_agent_output, expertize_agent_outputs, -1])
        except Exception as e:
            print('error: ', e)
            res.append([index, image_info, meme_text, '-1', '-1', '-1', '-1', e])
            
        
        df_res = pd.DataFrame(res, columns=['index', 'image_info', 'meme_text', 'figurative_agent_output', 'planner_agent_output', 'orchestrator_agent_output', 'expertize_agent_outputs', 'error_info'])
        df_res.to_csv(res_base_pth + '/' + dataset_name + '/' + '{}-{}-{}{}.csv'.format(args.exp_name, model_name, mode, data_range), index=False)
        time_end = time.time()
        print('time cost', time_end - time_start, 's')
        
def run_MemeManager(args):
    model_name = args.model_name
    dataset_name = args.dataset_name
    mode = args.mode
    data_range = args.data_range
    server_port = args.server_port
    print("Arguments: %s", args)
    
    if dataset_name == 'MET-Meme_sampled':
        img_base_pth = dataset_base_pth + 'MET-Meme/data/v2/Eimages/Eimages/Eimages/'
        df_input = pd.read_csv(sample_base_pth + dataset_name + '.csv')
        image_info_col = 'file_name'
    elif dataset_name == 'HatReD_WOAH5_sampled':
        img_base_pth = dataset_base_pth + 'FHM-v1/data/img/'
        df_input = pd.read_csv(sample_base_pth + dataset_name + '.csv')
        image_info_col = 'img'
        
    if data_range == 'first':
        df_input = df_input.iloc[:len(df_input) // 2]
        print('process first half df input: ', df_input.shape)
    elif data_range == 'last':
        df_input = df_input.iloc[len(df_input) // 2:]
        print('process last half df input: ', df_input.shape)
    else:
        print('process all df input: ', df_input.shape)
        
    df_res_gpt_4o_mini = pd.read_csv(res_base_pth + dataset_name + '/gpt-4o-mini-all.csv')
    df_res_qwen_vl_72b_instruct = pd.read_csv(res_base_pth + dataset_name + '/qwen2.5-vl-72b-instruct-all.csv')
    
    if mode == 'debug':
        sample_size = 3
    elif mode == 'all':
        sample_size = df_input.shape[0]
    elif mode == 'test':
        sample_size = max(100, df_input.shape[0])
    else:
        print('mode error! now the value is: ', mode)
        
    res = []
    for img_index in range(args.start_index, sample_size):
        time_start = time.time()
        print('now processing index: ', img_index)
        img_info = df_input.iloc[img_index][image_info_col]
        img_pth = img_base_pth + img_info
        meme_text = df_input.iloc[img_index]['text']
        
        
        gpt_4o_mini_index = df_res_gpt_4o_mini[df_res_gpt_4o_mini['image_info'] == img_info].index[0]
        qwen_72b_index = df_res_qwen_vl_72b_instruct[df_res_qwen_vl_72b_instruct['image_info'] == img_info].index[0]
        if dataset_name == 'MET-Meme_sampled':
            background_info = {
                'meme text': meme_text,
                'sentiment category': df_input.iloc[img_index]['sentiment category'][2:-1],
                'sentiment intensity': df_input.iloc[img_index]['sentiment degree'][2:-1],
                'intention': df_input.iloc[img_index]['intention detection'][2:-1],
                'metaphor occurrence':  df_input.iloc[img_index]['metaphor occurrence'],  
                'metaphor category':  df_input.iloc[img_index]['metaphor category'],  
                'metaphor target':  df_input.iloc[img_index]['target domain'],
                'metaphor source':  df_input.iloc[img_index]['source domain'],
                'metaphor target modality':  df_input.iloc[img_index]['target modality'],
                'metaphor source modality':  df_input.iloc[img_index]['source modality']
            }
        elif dataset_name == 'HatReD_WOAH5_sampled':
            background_info = {
                'meme text': meme_text,
                'race': df_input.iloc[img_index]['race'],
                'entity': df_input.iloc[img_index]['entity'],
                'hateful lable': df_input.iloc[img_index]['gold_hate'],
                'target group type':  df_input.iloc[img_index]['gold_pc'],  
                'target group detail':  df_input.iloc[img_index]['target'],  
                'attack type':  df_input.iloc[img_index]['gold_attack'],
                'reason': df_input.iloc[img_index]['reasonings'] 
            }

        figurative_agent_info = {
            'agent 1': df_res_gpt_4o_mini.iloc[gpt_4o_mini_index]['figurative_agent_output'],
            'agent 2': df_res_qwen_vl_72b_instruct.iloc[qwen_72b_index]['figurative_agent_output'],
        }

        planner_agent_info = {
            'agent 1': df_res_gpt_4o_mini.iloc[gpt_4o_mini_index]['planner_agent_output'],
            'agent 2': df_res_qwen_vl_72b_instruct.iloc[qwen_72b_index]['planner_agent_output'],
        }

        expertize_agent_info = {
            'agent 1': df_res_gpt_4o_mini.iloc[gpt_4o_mini_index]['expertize_agent_outputs'],
            'agent 2': df_res_qwen_vl_72b_instruct.iloc[qwen_72b_index]['expertize_agent_outputs'],
        }

        orchestrator_agent_info = {
            'agent 1': df_res_gpt_4o_mini.iloc[gpt_4o_mini_index]['orchestrator_agent_output'],
            'agent 2': df_res_qwen_vl_72b_instruct.iloc[qwen_72b_index]['orchestrator_agent_output'],
        }

        package_info = {
            'background_info': background_info,
            'figurative_agent_info': figurative_agent_info,
            'planner_agent_info': planner_agent_info,
            'expertize_agent_info': expertize_agent_info,
            'orchestrator_agent_info': orchestrator_agent_info
        }
    
        try:
            #print('meme_agent port: ', server_port)
            agents_outputs = MemeManager(model_name=model_name, 
                        input_img_pth=img_pth, 
                        meme_text=meme_text, 
                        server_port=None, 
                        package_info=package_info)
            figurative_agent_output = agents_outputs[0]
            planner_agent_output = agents_outputs[1]
            orchestrator_agent_output = agents_outputs[-1]
            expertize_agent_outputs = [agents_outputs[2:-1]]
            res.append([img_index, img_info, meme_text, figurative_agent_output, planner_agent_output, orchestrator_agent_output, expertize_agent_outputs, -1])
        except Exception as e:
            print('error: ', e)
            res.append([img_index, img_info, meme_text, '-1', '-1', '-1', '-1', e])
            
        
        df_res = pd.DataFrame(res, columns=['index', 'image_info', 'meme_text', 'figurative_agent_output', 'planner_agent_output', 'orchestrator_agent_output', 'expertize_agent_outputs', 'error_info'])
        df_res.to_csv(res_base_pth + '/' + dataset_name + '/' + 'manager-{}-{}{}.csv'.format(model_name, mode, data_range), index=False)
        time_end = time.time()
        print('time cost', time_end - time_start, 's')

# ['wo_figurative', 'wo_planner', 'whole_exp', 'manager_exp', 'wo_planner_and_expertize']
if __name__ == '__main__':
    args = init_args_agents()
    if args.exp_name in ['whole_exp', 'wo_figurative', 'wo_planner', 'wo_planner_and_expertize', 'wo_expertize', 'wo_figurative_pass']:
        print('run exp: ', args.exp_name)
        run_agents(args)  
    elif args.exp_name == 'manager_exp':
        print('run manager_exp')
        run_MemeManager(args)
    
    
    


