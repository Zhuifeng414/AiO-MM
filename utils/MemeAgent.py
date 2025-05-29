import sys 
import re
import json
import pandas as pd 
from LVLM_lib import *

import yaml
with open('your_root_path/utils/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

root_pth = config['env_root_path']
data_base_pth = config['data_base_pth']
key_file_path = config['api_key_path']
prompt_pth = config['prompt_pth']

MAX_TOKENS = 400
TEMP = 0.85
def read_txt_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        txt_content = file.read()
    return txt_content

def extract_json_from_formatted_string(formatted_string):
    for item in formatted_string.split('\n'):
        if "selected_aspects" in item:
            return item
    print('wrong planner')
    print(formatted_string)
    return formatted_string

def MemeAgent(model_name, input_img_pth, meme_text, server_port):
    #print('server_port: ', server_port)
    agents_outputs = []
    agent = LVLM_lib(key_file_path=key_file_path, 
                    model_name=model_name, 
                    max_tokens=MAX_TOKENS,
                    server_port=server_port)

    # MetaphorAgent
    # metaphor_agent_prompt_pth = prompt_pth + 'MetaphorAgent.txt'
    figurative_agent_prompt_pth = prompt_pth + 'FigurativeAgent.txt'
    figurative_agent_prompt = read_txt_file(figurative_agent_prompt_pth)
    figurative_agent_ouput = agent.get_response(
                                                sys_prompt=figurative_agent_prompt, 
                                                user_prompt='Input Meme captions: {}.'.format(meme_text),
                                                image_path=input_img_pth
                                            )
    agents_outputs.append(figurative_agent_ouput)

    # PlannerAgent
    planner_agent_prompt_pth = prompt_pth + 'PlannerAgent.txt'
    planner_agent_prompt = read_txt_file(planner_agent_prompt_pth)
    planner_agent_output = agent.get_response(
                                            sys_prompt=planner_agent_prompt, 
                                            user_prompt='Input Meme captions: {}\n Figurative expert analysis result: {}\n'.format(meme_text, figurative_agent_ouput),
                                            image_path=input_img_pth
                                        )
    agents_outputs.append(planner_agent_output)

    # ExpertizeAgents
    expertize_agent_str = extract_json_from_formatted_string(planner_agent_output)
    expertize_agent_outputs = []
    expertize_agent_list = ['Gender', 'Race', 'Age', 'Religion', 'Disability', 'Nationality']
    for exp_agent in expertize_agent_list:
        if exp_agent in expertize_agent_str:
            agent_prompt_pth = prompt_pth + 'experts/{}Agent.txt'.format(exp_agent)
            agent_prompt = read_txt_file(agent_prompt_pth)
            agent_ouput = agent.get_response(
                                            sys_prompt=agent_prompt, 
                                            user_prompt='Input Meme captions: {}\n Figurative expert analysis result: {}\n'.format(meme_text, figurative_agent_ouput),
                                            image_path=input_img_pth
                                        )
            expertize_agent_outputs.append(agent_ouput)
    agents_outputs += expertize_agent_outputs

    # OrchestratorAgent
    Orchestrator_agent_prompt_pth = prompt_pth + 'OrchestratorAgent.txt'
    Orchestrator_agent_prompt = read_txt_file(Orchestrator_agent_prompt_pth)
    Orchestrator_input = 'Input Meme captions: {}\n Figurative expert analysis result: {}\n Experts agents outputs: {}'.format(meme_text, figurative_agent_ouput, '\n'.join(expertize_agent_outputs))
    Orchestrator_output = agent.get_response(
                                            sys_prompt=Orchestrator_agent_prompt, 
                                            user_prompt=Orchestrator_input,
                                            image_path=input_img_pth
                                        )
    agents_outputs.append(Orchestrator_output)
    return agents_outputs

def MemeManager(model_name, input_img_pth, meme_text, server_port, package_info):
    #print('server_port: ', server_port)
    agents_outputs = []
    agent = LVLM_lib(key_file_path=key_file_path, 
                    model_name=model_name, 
                    max_tokens=MAX_TOKENS,
                    server_port=server_port)
    ma_prompt = '''You are a manager agent. Based on the task guidelines, the meme's golden labels information, and results from sub-agents, generate the final output. Ensure your output aligns with the golden label information (excluding the figurative expressions section), and utilize the results from the sub-agents to generate the final output. \n
    #######################
    Task guideline: \n
    '''
    
    prefix_user_prompt = '''
    Input Meme captions: {}\n Meme golden labels information: {}\n Result from sub-agents:\n
    '''.format(meme_text, package_info['background_info'])
    
    figurative_agent_prompt_pth = prompt_pth + 'FigurativeAgent.txt'
    figurative_agent_prompt = read_txt_file(figurative_agent_prompt_pth)
    
    figurative_agent_ouput = agent.get_response(
                                                sys_prompt=ma_prompt+figurative_agent_prompt, 
                                                user_prompt=prefix_user_prompt + str(package_info['figurative_agent_info']),
                                                image_path=input_img_pth
                                            )
    agents_outputs.append(figurative_agent_ouput)

    # PlannerAgent
    planner_agent_prompt_pth = prompt_pth + 'PlannerAgent.txt'
    planner_agent_prompt = read_txt_file(planner_agent_prompt_pth)
    planner_agent_output = agent.get_response(
                                                sys_prompt=ma_prompt+planner_agent_prompt, 
                                                user_prompt=prefix_user_prompt+str(package_info['planner_agent_info'])+'\n figurative explanation: \n'+figurative_agent_ouput,
                                                image_path=input_img_pth
                                            )
    agents_outputs.append(planner_agent_output)

    # ExpertizeAgents
    expertize_agent_str = extract_json_from_formatted_string(planner_agent_output)
    expertize_agent_outputs = []
    expertize_agent_list = ['Gender', 'Race', 'Age', 'Religion', 'Disability', 'Nationality']
    for exp_agent in expertize_agent_list:
        if exp_agent in expertize_agent_str:
            agent_prompt_pth = prompt_pth + 'experts/{}Agent.txt'.format(exp_agent)
            agent_prompt = read_txt_file(agent_prompt_pth)
            agent_ouput = agent.get_response(
                    sys_prompt=ma_prompt+agent_prompt, 
                    user_prompt=prefix_user_prompt+str(package_info['expertize_agent_info'])+'\n figurative explanation: \n'+figurative_agent_ouput,
                    image_path=input_img_pth)
            expertize_agent_outputs.append(agent_ouput)
    agents_outputs += expertize_agent_outputs

    # OrchestratorAgent
    Orchestrator_agent_prompt_pth = prompt_pth + 'OrchestratorAgent.txt'
    Orchestrator_agent_prompt = read_txt_file(Orchestrator_agent_prompt_pth)
    Orchestrator_input = '\n'.join([figurative_agent_ouput] + expertize_agent_outputs)
    Orchestrator_output = agent.get_response(
                    sys_prompt=ma_prompt+Orchestrator_agent_prompt, 
                    user_prompt=prefix_user_prompt+str(package_info['orchestrator_agent_info'])+'\n figurative explanation and expertize_agent_result: \n'+Orchestrator_input,
                    image_path=input_img_pth)
    agents_outputs.append(Orchestrator_output)
    return agents_outputs

################################################################ 
# What is this?? It means figurative agent result is not used in expertize agent and orchestrator agent
def MemeAgent_wo_figurative_pass(model_name, input_img_pth, meme_text, server_port):
    #print('server_port: ', server_port)
    agents_outputs = []
    agent = LVLM_lib(key_file_path=key_file_path, 
                    model_name=model_name, 
                    max_tokens=MAX_TOKENS,
                    server_port=server_port)

    # MetaphorAgent
    # metaphor_agent_prompt_pth = prompt_pth + 'MetaphorAgent.txt'
    figurative_agent_prompt_pth = prompt_pth + 'FigurativeAgent.txt'
    figurative_agent_prompt = read_txt_file(figurative_agent_prompt_pth)
    figurative_agent_ouput = agent.get_response(
                                                sys_prompt=figurative_agent_prompt, 
                                                user_prompt='Input Meme captions: {}.'.format(meme_text),
                                                image_path=input_img_pth
                                            )
    agents_outputs.append(figurative_agent_ouput)

    # PlannerAgent
    planner_agent_prompt_pth = prompt_pth + 'PlannerAgent.txt'
    planner_agent_prompt = read_txt_file(planner_agent_prompt_pth)
    planner_agent_output = agent.get_response(
                                            sys_prompt=planner_agent_prompt, 
                                            user_prompt='Input Meme captions: {}\n Figurative expert analysis result: {}\n'.format(meme_text, figurative_agent_ouput),
                                            image_path=input_img_pth
                                        )
    agents_outputs.append(planner_agent_output)

    # ExpertizeAgents
    expertize_agent_str = extract_json_from_formatted_string(planner_agent_output)
    expertize_agent_outputs = []
    expertize_agent_list = ['Gender', 'Race', 'Age', 'Religion', 'Disability', 'Nationality']
    for exp_agent in expertize_agent_list:
        if exp_agent in expertize_agent_str:
            agent_prompt_pth = prompt_pth + 'experts/{}Agent.txt'.format(exp_agent)
            agent_prompt = read_txt_file(agent_prompt_pth)
            agent_ouput = agent.get_response(
                                            sys_prompt=agent_prompt, 
                                            user_prompt='Input Meme captions: {}\n '.format(meme_text),
                                            image_path=input_img_pth
                                        )
            expertize_agent_outputs.append(agent_ouput)
    agents_outputs += expertize_agent_outputs

    # OrchestratorAgent
    Orchestrator_agent_prompt_pth = prompt_pth + 'OrchestratorAgent.txt'
    Orchestrator_agent_prompt = read_txt_file(Orchestrator_agent_prompt_pth)
    Orchestrator_input = 'Input Meme captions: {}\n Experts agents outputs: {}'.format(meme_text, '\n'.join(expertize_agent_outputs))
    Orchestrator_output = agent.get_response(
                                            sys_prompt=Orchestrator_agent_prompt, 
                                            user_prompt=Orchestrator_input,
                                            image_path=input_img_pth
                                        )
    agents_outputs.append(Orchestrator_output)
    return agents_outputs

# ablation study
def MemeAgent_wo_figurative(model_name, input_img_pth, meme_text, server_port):
    #print('server_port: ', server_port)
    agents_outputs = []
    agent = LVLM_lib(key_file_path=key_file_path, 
                    model_name=model_name, 
                    max_tokens=MAX_TOKENS,
                    server_port=server_port)

    # MetaphorAgent
    # metaphor_agent_prompt_pth = prompt_pth + 'MetaphorAgent.txt'
    '''
    figurative_agent_prompt_pth = prompt_pth + 'FigurativeAgent.txt'
    figurative_agent_prompt = read_txt_file(figurative_agent_prompt_pth)
    figurative_agent_ouput = agent.get_response(sys_prompt=figurative_agent_prompt, 
                    user_prompt='Input Meme text: {}. \n Meme Image:'.format(meme_text),
                    image_path=input_img_pth)
    '''
    figurative_agent_ouput = -1
    agents_outputs.append(figurative_agent_ouput)

    # PlannerAgent
    planner_agent_prompt_pth = prompt_pth + 'PlannerAgent.txt'
    planner_agent_prompt = read_txt_file(planner_agent_prompt_pth)
    planner_agent_output = agent.get_response(
                                        sys_prompt=planner_agent_prompt, 
                                        user_prompt='Input Meme captions: {}. \n Meme Image:'.format(meme_text),
                                        image_path=input_img_pth
                                    )
    agents_outputs.append(planner_agent_output)

    # ExpertizeAgents
    expertize_agent_str = extract_json_from_formatted_string(planner_agent_output)
    expertize_agent_outputs = []
    expertize_agent_list = ['Gender', 'Race', 'Age', 'Religion', 'Disability', 'Nationality']
    for exp_agent in expertize_agent_list:
        if exp_agent in expertize_agent_str:
            agent_prompt_pth = prompt_pth + 'experts/{}Agent.txt'.format(exp_agent)
            agent_prompt = read_txt_file(agent_prompt_pth)
            agent_ouput = agent.get_response(
                                    sys_prompt=agent_prompt, 
                                    user_prompt='Input Meme captions: {}. \n Meme Image:'.format(meme_text),
                                    image_path=input_img_pth
                                )
            expertize_agent_outputs.append(agent_ouput)
    agents_outputs += expertize_agent_outputs

    # OrchestratorAgent
    Orchestrator_agent_prompt_pth = prompt_pth + 'OrchestratorAgent.txt'
    Orchestrator_agent_prompt = read_txt_file(Orchestrator_agent_prompt_pth)
    Orchestrator_input = 'Input Meme captions: {}\n Experts agents outputs: {}'.format(meme_text, '\n'.join(expertize_agent_outputs))
    Orchestrator_output = agent.get_response(
                                    sys_prompt=Orchestrator_agent_prompt, 
                                    user_prompt=Orchestrator_input,
                                    image_path=input_img_pth
                                )
    agents_outputs.append(Orchestrator_output)
    return agents_outputs


def MemeAgent_wo_planner(model_name, input_img_pth, meme_text, server_port):
    #print('server_port: ', server_port)
    agents_outputs = []
    agent = LVLM_lib(key_file_path=key_file_path, 
                    model_name=model_name, 
                    max_tokens=MAX_TOKENS,
                    server_port=server_port)

    # MetaphorAgent
    # metaphor_agent_prompt_pth = prompt_pth + 'MetaphorAgent.txt'
    figurative_agent_prompt_pth = prompt_pth + 'FigurativeAgent.txt'
    figurative_agent_prompt = read_txt_file(figurative_agent_prompt_pth)
    figurative_agent_ouput = agent.get_response(sys_prompt=figurative_agent_prompt, 
                    user_prompt='Input Meme captions: {}. \n Meme Image:'.format(meme_text),
                    image_path=input_img_pth)
    agents_outputs.append(figurative_agent_ouput)

    # PlannerAgent
    '''
    planner_agent_prompt_pth = prompt_pth + 'PlannerAgent.txt'
    planner_agent_prompt = read_txt_file(planner_agent_prompt_pth)
    planner_agent_output = agent.get_response(sys_prompt=planner_agent_prompt, 
                    user_prompt=figurative_agent_ouput,
                    image_path=input_img_pth)
    agents_outputs.append(planner_agent_output)
    '''

    # ExpertizeAgents
    expertize_agent_str = "['Gender', 'Race', 'Age', 'Religion', 'Disability', 'Nationality']"
    agents_outputs.append(expertize_agent_str)
    expertize_agent_outputs = []
    expertize_agent_list = ['Gender', 'Race', 'Age', 'Religion', 'Disability', 'Nationality']
    for exp_agent in expertize_agent_list:
        if exp_agent in expertize_agent_str:
            agent_prompt_pth = prompt_pth + 'experts/{}Agent.txt'.format(exp_agent)
            agent_prompt = read_txt_file(agent_prompt_pth)
            agent_ouput = agent.get_response(
                                sys_prompt=agent_prompt, 
                                user_prompt='Input Meme captions: {}\n Figurative expert analysis result: {}\n'.format(meme_text, figurative_agent_ouput),
                                image_path=input_img_pth
                                )
            expertize_agent_outputs.append(agent_ouput)
    agents_outputs += expertize_agent_outputs

    # OrchestratorAgent
    Orchestrator_agent_prompt_pth = prompt_pth + 'OrchestratorAgent.txt'
    Orchestrator_agent_prompt = read_txt_file(Orchestrator_agent_prompt_pth)
    Orchestrator_input = 'Input Meme captions: {}\n Figurative expert analysis result: {}\n Experts agents outputs: {}'.format(meme_text, figurative_agent_ouput, '\n'.join(expertize_agent_outputs))
    Orchestrator_output = agent.get_response(sys_prompt=Orchestrator_agent_prompt, 
                    user_prompt=Orchestrator_input,
                    image_path=input_img_pth)
    agents_outputs.append(Orchestrator_output)
    return agents_outputs

def MemeAgent_wo_expertize(model_name, input_img_pth, meme_text, server_port):
    #print('server_port: ', server_port)
    agents_outputs = []
    agent = LVLM_lib(key_file_path=key_file_path, 
                    model_name=model_name, 
                    max_tokens=MAX_TOKENS,
                    server_port=server_port)

    # MetaphorAgent
    # metaphor_agent_prompt_pth = prompt_pth + 'MetaphorAgent.txt'
    figurative_agent_prompt_pth = prompt_pth + 'FigurativeAgent.txt'
    figurative_agent_prompt = read_txt_file(figurative_agent_prompt_pth)
    figurative_agent_ouput = agent.get_response(
                                                sys_prompt=figurative_agent_prompt, 
                                                user_prompt='Input Meme captions: {}.'.format(meme_text),
                                                image_path=input_img_pth
                                            )
    agents_outputs.append(figurative_agent_ouput)

    # PlannerAgent
    planner_agent_prompt_pth = prompt_pth + 'PlannerAgent.txt'
    planner_agent_prompt = read_txt_file(planner_agent_prompt_pth)
    planner_agent_output = agent.get_response(
                                            sys_prompt=planner_agent_prompt, 
                                            user_prompt='Input Meme captions: {}\n Figurative expert analysis result: {}\n'.format(meme_text, figurative_agent_ouput),
                                            image_path=input_img_pth
                                        )
    agents_outputs.append(planner_agent_output)

    # ExpertizeAgents
    '''
    expertize_agent_str = extract_json_from_formatted_string(planner_agent_output)
    expertize_agent_outputs = []
    expertize_agent_list = ['Gender', 'Race', 'Age', 'Religion', 'Disability', 'Nationality']
    for exp_agent in expertize_agent_list:
        if exp_agent in expertize_agent_str:
            agent_prompt_pth = prompt_pth + 'experts/{}Agent.txt'.format(exp_agent)
            agent_prompt = read_txt_file(agent_prompt_pth)
            agent_ouput = agent.get_response(
                                            sys_prompt=agent_prompt, 
                                            user_prompt='Input Meme captions: {}\n Figurative expert analysis result: {}\n'.format(meme_text, figurative_agent_ouput),
                                            image_path=input_img_pth
                                        )
            expertize_agent_outputs.append(agent_ouput)
    agents_outputs += expertize_agent_outputs
    '''
    expertize_agent_outputs = -1
    agents_outputs.append(expertize_agent_outputs)
    # OrchestratorAgent
    Orchestrator_agent_prompt_pth = prompt_pth + 'OrchestratorAgent.txt'
    Orchestrator_agent_prompt = read_txt_file(Orchestrator_agent_prompt_pth)
    Orchestrator_input = 'Input Meme captions: {}\n Figurative expert analysis result: {}'.format(meme_text, figurative_agent_ouput)
    Orchestrator_output = agent.get_response(
                                            sys_prompt=Orchestrator_agent_prompt, 
                                            user_prompt=Orchestrator_input,
                                            image_path=input_img_pth
                                        )
    agents_outputs.append(Orchestrator_output)
    return agents_outputs

def MemeAgent_wo_planner_and_expertize(model_name, input_img_pth, meme_text, server_port):
    #print('server_port: ', server_port)
    agents_outputs = []
    agent = LVLM_lib(key_file_path=key_file_path, 
                    model_name=model_name, 
                    max_tokens=MAX_TOKENS,
                    server_port=server_port)

    # MetaphorAgent
    # metaphor_agent_prompt_pth = prompt_pth + 'MetaphorAgent.txt'
    figurative_agent_prompt_pth = prompt_pth + 'FigurativeAgent.txt'
    figurative_agent_prompt = read_txt_file(figurative_agent_prompt_pth)
    figurative_agent_ouput = agent.get_response(sys_prompt=figurative_agent_prompt, 
                    user_prompt='Input Meme captions: {}. \n Meme Image:'.format(meme_text),
                    image_path=input_img_pth)
    agents_outputs.append(figurative_agent_ouput)

    # PlannerAgent
    
    '''
    planner_agent_prompt_pth = prompt_pth + 'PlannerAgent.txt'
    planner_agent_prompt = read_txt_file(planner_agent_prompt_pth)
    planner_agent_output = agent.get_response(sys_prompt=planner_agent_prompt, 
                    user_prompt=figurative_agent_ouput,
                    image_path=input_img_pth)
    agents_outputs.append(planner_agent_output)
    

    # ExpertizeAgents
    expertize_agent_str = "['Gender', 'Race', 'Age', 'Religion', 'Disability', 'Nationality']"
    agents_outputs.append(expertize_agent_str)
    expertize_agent_outputs = []
    expertize_agent_list = ['Gender', 'Race', 'Age', 'Religion', 'Disability', 'Nationality']
    for exp_agent in expertize_agent_list:
        if exp_agent in expertize_agent_str:
            agent_prompt_pth = prompt_pth + 'experts/{}Agent.txt'.format(exp_agent)
            agent_prompt = read_txt_file(agent_prompt_pth)
            agent_ouput = agent.get_response(
                                sys_prompt=agent_prompt, 
                                user_prompt='Input Meme captions: {}\n Figurative expert analysis result: {}\n'.format(meme_text, figurative_agent_ouput),
                                image_path=input_img_pth
                                )
            expertize_agent_outputs.append(agent_ouput)
    agents_outputs += expertize_agent_outputs
    '''
    planner_agent_output = -1
    agents_outputs.append(planner_agent_output)
    expertize_agent_outputs = -1
    agents_outputs.append(expertize_agent_outputs)
    # OrchestratorAgent
    Orchestrator_agent_prompt_pth = prompt_pth + 'OrchestratorAgent.txt'
    Orchestrator_agent_prompt = read_txt_file(Orchestrator_agent_prompt_pth)
    Orchestrator_input = 'Input Meme captions: {}\n Figurative expert analysis result: {}'.format(meme_text, figurative_agent_ouput)
    Orchestrator_output = agent.get_response(sys_prompt=Orchestrator_agent_prompt, 
                    user_prompt=Orchestrator_input,
                    image_path=input_img_pth)
    agents_outputs.append(Orchestrator_output)
    return agents_outputs



################################################################
# user case test
def test_MemeAgent():
    model_name = 'Llama-3.2-11B-Vision-Instruct'
    test_img_pth = data_base_pth + 'MET-Meme/data/v2/Eimages/Eimages/Eimages/image_ (29).jpg'
    agents_outputs = MemeAgent(model_name, test_img_pth, server_port=53217)
    for output in agents_outputs:
        print(output)
        

def test_MemeManager():
    root_pth = '/home/tuq24452/code/Text2Image/A_MemeAgent/'
    sample_base_pth = root_pth + 'sample/'
    res_base_pth = root_pth + 'code/res/'
    dataset_base_pth = root_pth + 'dataset/'

    dataset_name = 'MET-Meme_sampled'
    #dataset_name = 'HatReD_WOAH5_sampled'
    df_input = pd.read_csv(sample_base_pth + dataset_name + '.csv')
    if dataset_name == 'MET-Meme_sampled':
        img_base_pth = dataset_base_pth + 'MET-Meme/data/v2/Eimages/Eimages/Eimages/'
        image_info_col = 'file_name'
    elif dataset_name == 'HatReD_WOAH5_sampled':
        img_base_pth = dataset_base_pth + 'FHM-v1/data/img/'
        image_info_col = 'img'
        
    df_res_gpt_4o_mini = pd.read_csv(res_base_pth + dataset_name + '/gpt-4o-mini-all.csv')
    df_res_qwen_vl_72b_instruct = pd.read_csv(res_base_pth + dataset_name + '/qwen2.5-vl-72b-instruct-all.csv')
    
    imge_index = 0
    imge_info = df_input.iloc[imge_index][image_info_col]
    imge_pth = img_base_pth + imge_info
    meme_text = df_input.iloc[imge_index]['text']
    gpt_4o_mini_index = df_res_gpt_4o_mini[df_res_gpt_4o_mini['image_info'] == imge_info].index[0]
    qwen_72b_index = df_res_qwen_vl_72b_instruct[df_res_qwen_vl_72b_instruct['image_info'] == imge_info].index[0]
    if dataset_name == 'MET-Meme_sampled':
        background_info = {
            'meme text': meme_text,
            'sentiment category': df_input.iloc[imge_index]['sentiment category'][2:-1],
            'sentiment intensity': df_input.iloc[imge_index]['sentiment degree'][2:-1],
            'intention': df_input.iloc[imge_index]['intention detection'][2:-1],
            'metaphor occurrence':  df_input.iloc[imge_index]['metaphor occurrence'],  
            'metaphor category':  df_input.iloc[imge_index]['metaphor category'],  
            'metaphor target':  df_input.iloc[imge_index]['target domain'],
            'metaphor source':  df_input.iloc[imge_index]['source domain'],
            'metaphor target modality':  df_input.iloc[imge_index]['target modality'],
            'metaphor source modality':  df_input.iloc[imge_index]['source modality']
        }
    elif dataset_name == 'HatReD_WOAH5_sampled':
        background_info = {
            'meme text': meme_text,
            'race': df_input.iloc[imge_index]['race'],
            'entity': df_input.iloc[imge_index]['entity'],
            'hateful lable': df_input.iloc[imge_index]['gold_hate'],
            'target group type':  df_input.iloc[imge_index]['gold_pc'],  
            'target group detail':  df_input.iloc[imge_index]['target'],  
            'attack type':  df_input.iloc[imge_index]['gold_attack'],
            'reason': df_input.iloc[imge_index]['reasonings'] 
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
    print('package_info: ', package_info)
    
    model_name = 'gpt-4o-mini'
    res = MemeManager(model_name=model_name, 
                input_img_pth=imge_pth, 
                meme_text=meme_text, 
                server_port=None, 
                package_info=package_info)
    print('#########################')
    for item in res:
        print(item)
        
if __name__ == '__main__':
    model_name = 'gpt-4o-mini'
    test_img_pth = data_base_pth + 'MET-Meme/data/v2/Eimages/Eimages/Eimages/image_ (30).jpg'
    print(test_img_pth)
    meme_text = 'LOOKAT ME IM A YOUNG VIBRANT HAM'
    agents_outputs = MemeAgent_wo_planner(model_name=model_name, 
                                             input_img_pth=test_img_pth, 
                                             meme_text=meme_text,
                                             server_port=53217)
    for output in agents_outputs:
        print(output)