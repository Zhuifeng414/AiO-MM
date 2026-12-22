import os
import random
import pandas as pd 
from PIL import Image
import yaml
with open('your_root_path/utils/config.yaml', 'r') as f:
    config = yaml.safe_load(f)
    
root_pth = config['env_root_path']
prompt_pth = config['prompt_pth']
img_base_pth = config['img_base_path']
MET_img_base_pth = img_base_pth + 'MET-Meme/data/v2/Eimages/Eimages/Eimages/'
Hat_img_base_pth = img_base_pth + 'FHM-v1/data/img/'

def read_txt_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        txt_content = file.read()
    return txt_content

# FigurativeAgent.txt
# OrchestratorAgent.txt
# PlannerAgent.txt
# experts/AgeAgent.txt
# experts/DisabilityAgent.txt
# experts/GenderAgent.txt
# experts/NationalityAgent.txt
# experts/RaceAgent.txt
# experts/ReligionAgent.txt
def load_agent_prompt():
    agent_prompt_dict = {}
    for agent_name in ['Figurative', 'Orchestrator', 'Planner', 'experts/Age', 'experts/Disability', 'experts/Gender', 'experts/Nationality', 'experts/Race', 'experts/Religion']:
        file_path = os.path.join(prompt_pth, f'{agent_name}Agent.txt')
        agent_prompt_dict[agent_name] = read_txt_file(file_path)
    return agent_prompt_dict

def convert_to_conversation(instruction, meme_image, label):
    conversation = [
        { "role": "user",
          "content" : [
            {"type" : "text",  "text"  : instruction},
            {"type" : "image", "image" : meme_image} ]
        },
        { "role" : "assistant",
          "content" : [
            {"type" : "text",  "text"  : label} ]
        },
    ]
    return { "messages" : conversation }

def get_instruction_label_figurative(row, agent_prompt_dict):
    figurative_agent_prompt = agent_prompt_dict['Figurative']
    instruction = "{}\n Input meme captions: {}. Based on the meme image and captions, now analyse the figurative expressions.".format(figurative_agent_prompt, row['meme_text']) 
    label = row['figurative_agent_output']
    return instruction, label

def get_instruction_label_planner(row, agent_prompt_dict):
    planner_agent_prompt = agent_prompt_dict['Planner']
    meme_text = row['meme_text']
    figurative_agent_output = row['figurative_agent_output']
    user_prompt='Input Meme captions: {}\n Figurative expert analysis result: {}\n'.format(meme_text, figurative_agent_output)
    instruction = "{}\n {}".format(user_prompt, planner_agent_prompt) 
    label = row['planner_agent_output']
    return instruction, label

def get_instruction_label_orchestrator(row, agent_prompt_dict):
    orchestrator_agent_prompt = agent_prompt_dict['Orchestrator']
    meme_text = row['meme_text']
    figurative_agent_output = row['figurative_agent_output']
    expertize_agent_outputs = str(row['expertize_agent_outputs'])
    user_prompt = 'Input Meme captions: {}\n Figurative expert analysis result: {}\n Experts agents outputs: {}'.format(meme_text, figurative_agent_output, expertize_agent_outputs)
    instruction = "{}\n {}".format(user_prompt, orchestrator_agent_prompt) 
    label = row['orchestrator_agent_output']
    return instruction, label

def get_instruction_label_experts(row, agent_prompt_dict):
    instruction_label_list = []
    expert_res_list = eval(row['expertize_agent_outputs'])[0]
    meme_text = row['meme_text']
    for expert_res in expert_res_list:
        expert_type = eval(expert_res)['analysis_domain']
        if expert_type in ['Age', 'Disability', 'Gender', 'Nationality', 'Race', 'Religion']:
            figurative_agent_ouput = row['figurative_agent_output']
            expert_agent_prompt = agent_prompt_dict['experts/{}'.format(expert_type)]
            user_prompt='Input Meme captions: {}\n Figurative expert analysis result: {}\n'.format(meme_text, figurative_agent_ouput)
            instruction = "{}\n {}".format(user_prompt, expert_agent_prompt) 
            label = expert_res
            instruction_label_list.append([instruction, label])
    return instruction_label_list
    
def get_sample(sample_index, df_input, task_name):
    agent_prompt_dict = load_agent_prompt()
    row = df_input.iloc[sample_index]
    image_info = row['image_info']
    source = row['source']
    if source == 'HatReD':
        image_path = Hat_img_base_pth + image_info
    elif source == 'MET-Meme':
        image_path = MET_img_base_pth + image_info
        
    meme_image = Image.open(image_path)   
        
    if task_name == 'Figurative':
        try: 
            instruction, label = get_instruction_label_figurative(row, agent_prompt_dict)
            return [[instruction, image_path, meme_image, label]]
        except:
            print('Error in FigurativeAgent', sample_index)
            return [[None, None, None, None]]
        
    elif task_name == 'Planner':
        try:
            instruction, label = get_instruction_label_planner(row, agent_prompt_dict)
            return [[instruction, image_path, meme_image, label]]
        except:
            print('Error in PlannerAgent', sample_index)
            return [[None, None, None, None]]
        
    elif task_name == 'Orchestrator':
        try:
            instruction, label = get_instruction_label_orchestrator(row, agent_prompt_dict)
            return [[instruction, image_path, meme_image, label]]
        except:
            print('Error in OrchestratorAgent', sample_index)
            return [[None, None, None, None]]
        
    elif task_name == 'Experts':
        try:
            output_pairs = []
            instruction_label_list = get_instruction_label_experts(row, agent_prompt_dict)
            if len(instruction_label_list) == 0:
                return [[None, None, None, None]]
            else:
                for [instruction, label] in instruction_label_list:
                    output_pairs.append([instruction, image_path, meme_image, label])
                return output_pairs
        except:
            print('Error in experts', sample_index)
            return [[None, None, None, None]]
                
    
def get_train_dataset_ready(df_input, task_name):
    converted_dataset = []
    for i in range(df_input.shape[0]):
        sample_list = get_sample(i, df_input, task_name)
        for [instruction, image_path, meme_image, label] in sample_list:
            if instruction is None or image_path is None or meme_image is None or label is None:
                pass
            else:
                conversation = convert_to_conversation(instruction, meme_image, label)
                converted_dataset.append(conversation) 
    # shuffle the converted_dataset list
    random.shuffle(converted_dataset)
    return converted_dataset


def get_test_dataset_ready(df_input, task_name):
    converted_dataset = []
    for i in range(df_input.shape[0]):
        sample_list = get_sample(i, df_input, task_name)
        for [instruction, image_path, meme_image, label] in sample_list:
            if instruction is None or image_path is None or meme_image is None or label is None:
                pass
            else:
                converted_dataset.append([instruction, image_path, meme_image, label]) 
    return converted_dataset
            