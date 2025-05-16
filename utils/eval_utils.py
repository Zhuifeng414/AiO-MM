import re
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
import transformers
transformers.logging.set_verbosity_error()
from bert_score import score
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.metrics import f1_score, accuracy_score

root_pth = 'xxx'
sample_base_pth = root_pth + 'sample_all/'
res_base_pth = root_pth + 'code/res_all/'
prompt_base_pth = root_pth + 'code/prompt/'
dataset_base_pth = root_pth + 'dataset/'

def get_struct_json(input_str): 
    try:
        return eval(input_str.replace("```", '').replace('json', ''))
    except:
        return -1
 
def get_struct_figurative(input_str): 
    figurative_res = []
    match = re.search(r'\{.*\}', str(input_str), re.DOTALL)
    if match:
        input_str =  match.group(0) 
        
        for item in ['metaphor', 'simile', 'personification', 'hyperbole', 'irony']:
            if item in input_str.lower():
                figurative_res.append(item)
        return figurative_res
    else:
        return -1
    
def get_struct_group(input_str): 
    group_res = []
    match = re.search(r'\{.*\}', str(input_str), re.DOTALL)
    if match:
        input_str =  match.group(0) 
        
        for item in ['gender', 'race', 'age', 'disability', 'religion', 'nationality']:
            if item in input_str.lower():
                group_res.append(item)
        return group_res
    else:
        return -1
    
def get_struct_attack_type(input_str):
    attack_res = []
    match = re.search(r'\{.*\}', str(input_str), re.DOTALL)
    if match:
        input_str =  match.group(0) 
        inut_str_list = input_str.split('\n')
        for item in inut_str_list:
            if 'attack_type' in item:
                input_str = item
                break
        for item in ['dehumanizing', 'inferiority', 'inciting_violence', 'mocking', 'contempt', 'slurs', 'exclusion', 'none']:
            if item in input_str:
                attack_res.append(item)
        return attack_res
    else:
        return -1
    
def get_struct_sentiment(input_str):
    sentiment_res = []
    match = re.search(r'\{.*\}', str(input_str), re.DOTALL)
    if match:
        input_str =  match.group(0) 
        inut_str_list = input_str.split('\n')
        for item in inut_str_list:
            if 'overall_sentiment' in item:
                input_str = item
                break
        for item in ['happiness', 'love', 'anger', 'sorrow', 'fear', 'hate', 'surprise', 'neutral']:
            if item in input_str:
                sentiment_res.append(item)
        return sentiment_res
    else:
        return -1
    
def get_struct_intention(input_str):
    intention_res = []
    match = re.search(r'\{.*\}', str(input_str), re.DOTALL)
    if match:
        input_str =  match.group(0) 
        inut_str_list = input_str.split('\n')
        for item in inut_str_list:
            if 'overall_intention' in item:
                input_str = item
                break
        for item in ['interactive', 'expressive', 'purely' 'entertaining', 'offensive', 'other']:
            if item in input_str:
                intention_res.append(item)
        return intention_res
    else:
        return -1
    
def get_struct_intensity(input_str):
    intention_res = []
    match = re.search(r'\{.*\}', str(input_str), re.DOTALL)
    if match:
        input_str =  match.group(0) 
        inut_str_list = input_str.split('\n')
        for item in inut_str_list:
            if 'overall_intensity' in item:
                input_str = item
                break
        for item in ['not', 'slightly', 'mildly', 'very']:
            if item in input_str:
                intention_res.append(item)
        return intention_res
    else:
        return -1
        
def tp_fp_fn_func(label_list, pred_list):
    label_set = set(label_list)
    pred_set = set(pred_list)

    tp = len(label_set & pred_set)  # True Positives
    fp = len(pred_set - label_set)  # False Positives
    fn = len(label_set - pred_set)  # False Negatives
    return tp, fp, fn

def get_index_res(label_index, output_col, df_label, df_pred):
    image_info = df_label.iloc[label_index]['image_info']
    try:
        pred_index = int(df_pred[df_pred['image_info'] == image_info].index[0])
        label_res = df_label.iloc[label_index][output_col]
        pred_res = df_pred.iloc[pred_index][output_col]
        return label_res, pred_res
    except:
        return -1, -1
    
def get_acc_f1(y_true, y_pred):
    if len(y_true) == 0 and len(y_pred) == 0:
        return 1.0, 1.0
    tp, fp, fn = tp_fp_fn_func(y_true, y_pred)
    acc = (tp) / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
    precious = (tp) / (tp + fp) if (tp + fp) > 0 else 0
    recall = (tp) / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precious * recall) / (precious + recall) if (precious + recall) > 0 else 0
    return acc, f1

def get_bert_score(pred_list, label_list):
    bert_P, bert_R, bert_F1 = score(pred_list, label_list, lang='en', verbose=False)
    return bert_P.tolist(), bert_R.tolist(), bert_F1.tolist()

def extract_type_string(input_str):
    results = []
    # Find all occurrences of "type": ... and "reasoning": ...
    type_matches = re.findall(r"'type'\s*:\s*'([^']+)'", input_str)
    for t in type_matches:
        results.append({'type': t})
    return results

def extract_aspects_string(input_str):
    m = re.search(r"'selected_aspects'\s*:\s*\[([^\]]+)\]", input_str)
    if m:
        aspects = re.findall(r"'([^']+)'", m.group(1))
    else:
        aspects = []
    return {'selected_aspects': aspects}
    
    
def get_pred_label(data_tmp, dataset_name, model_name, index, task_name):
    df_input = data_tmp[dataset_name]['df_input']
    image_info_col = data_tmp[dataset_name]['image_info_col']
    img_base_pth = data_tmp[dataset_name]['img_base_pth']
    img_info = df_input.iloc[index][image_info_col]
    img_pth = img_base_pth + img_info
    meme_text = df_input.iloc[index]['text']
    
    pred_res = data_tmp[dataset_name][model_name]
    pred_res_index = pred_res[pred_res['image_info'] == img_info].index[0]
    pred_res_row = pred_res.iloc[pred_res_index]
    img_pth = img_base_pth + img_info
    pred_figurative= pred_res_row['figurative_agent_output']
    pred_planner = pred_res_row['planner_agent_output']
    pred_expertize = pred_res_row['expertize_agent_outputs']
    pred_orchestrator = pred_res_row['orchestrator_agent_output']
    
    label_res = data_tmp[dataset_name]['label']
    label_res_index = label_res[label_res['image_info'] == img_info].index[0]
    label_res_row = label_res.iloc[label_res_index]
    label_figurative= label_res_row['figurative_agent_output']
    label_planner = label_res_row['planner_agent_output']
    label_expertize = label_res_row['expertize_agent_outputs']
    label_orchestrator = label_res_row['orchestrator_agent_output']
    
    if task_name == 'figurative_agent_output':
        pred_res = pred_figurative
        label_res = label_figurative
    elif task_name == 'planner_agent_output':
        pred_res = pred_planner
        label_res = label_planner
    elif task_name == 'expertize_agent_outputs':
        pred_res = pred_expertize
        label_res = label_expertize
    elif task_name == 'orchestrator_agent_output':
        pred_res = pred_orchestrator
        label_res = label_orchestrator
    
    return img_pth, img_info, meme_text, pred_res, label_res

def analyse_figurative_acc_f1(pred_res, label_res):
    try:
        pred_res = eval(pred_res)
    except:
        pred_res = extract_type_string(pred_res)
        #print('pred_res: ', pred_res)
    try:   
        label_res = eval(label_res)
    except:
        label_res = extract_type_string(label_res)
        #print('label_res: ', label_res)  
    if (len(label_res)== 0) or ('type' not in label_res[0].keys()):
        return -1, -1
        
    elif (len(pred_res)== 0) or (not isinstance(pred_res[0], dict))  or ('type' not in pred_res[0].keys()) :
        return 0, 0
        
    else: 
        y_true = [item['type'] for item in label_res]
        y_pred = [item['type'] for item in pred_res]
        f1, acc = get_acc_f1(y_true, y_pred)
        return f1, acc
   
def analyse_planner_acc_f1(pred_res, label_res):
    try:
        pred_res = eval(pred_res)
    except:
        pred_res = extract_aspects_string(pred_res)
        #print('pred_res: ', pred_res)
    
    try:   
        label_res = eval(label_res)
    except:
        label_res = extract_aspects_string(label_res)
        #print('label_res: ', label_res)
        
    if ('selected_aspects' not in label_res.keys()):
        return -1, -1
        
    elif ('selected_aspects' not in pred_res.keys()) :
        return 0, 0
        
    else: 
        y_true = label_res['selected_aspects']
        y_pred = pred_res['selected_aspects']
        if len(y_true) == 0 and len(y_pred) == 0:
            return 1.0, 1.0
        else:
            f1, acc = get_acc_f1(y_true, y_pred)
        return f1, acc
    
def load_res(): 
    ## Load dataset
    root_pth = '/home/lei/OWL/code/MemeAgent/'
    sample_base_pth = root_pth + 'sample_all/'
    res_base_pth = root_pth + 'code/res_all/'
    prompt_base_pth = root_pth + 'code/prompt/'
    dataset_base_pth = root_pth + 'dataset/'

    data_tmp = {}
    # if dataset_name == 'MET-Meme_sampled':
    dataset_name = 'MET-Meme_sampled'

    img_base_pth = dataset_base_pth + 'MET-Meme/data/v2/Eimages/Eimages/Eimages/'
    df_input = pd.read_csv(sample_base_pth + dataset_name + '.csv')
    image_info_col = 'file_name'

    df_pred_qwen_7b_local = pd.read_csv(res_base_pth + dataset_name + '/clean/Qwen2.5-VL-7B-Instruct_local-all.csv')
    #df_pred_qwen_7b_local = df_pred_qwen_7b_local.reset_index(drop=True)
    df_pred_llama = pd.read_csv(res_base_pth + dataset_name + '/clean/Llama-3.2-11B-Vision-Instruct-all.csv')
    #df_pred_llama = df_pred_llama.reset_index(drop=True)
    df_pred_qwen_72b = pd.read_csv(res_base_pth + dataset_name + '/clean/qwen2.5-vl-72b-instruct-all.csv')
    df_pred_gpt_4o = pd.read_csv(res_base_pth + dataset_name + '/clean/gpt-4o-mini-all.csv')
    df_label = pd.read_csv(res_base_pth + dataset_name + '/clean/manager-gpt-4o-mini-all.csv')
    df_ft_llama = pd.read_csv(res_base_pth + dataset_name + '/clean/ft-llama-all.csv')
    df_llava = pd.read_csv(res_base_pth + dataset_name + '/clean/llava-all.csv')
    df_wo_figurative_pass = pd.read_csv(res_base_pth + dataset_name + '/clean/wo_figurative_pass-qwen2.5-vl-72b-instruct-all.csv')
    df_wo_figurative = pd.read_csv(res_base_pth + dataset_name + '/clean/wo_figurative-qwen2.5-vl-72b-instruct-all.csv')
    df_wo_planner = pd.read_csv(res_base_pth + dataset_name + '/clean/wo_planner-qwen2.5-vl-72b-instruct-all.csv')
    df_wo_expertize = pd.read_csv(res_base_pth + dataset_name + '/clean/wo_expertize-qwen2.5-vl-72b-instruct-all.csv')
    df_wo_planner_and_expertize = pd.read_csv(res_base_pth + dataset_name + '/clean/wo_planner_and_expertize-qwen2.5-vl-72b-instruct-all.csv')

    #####################################
    data_tmp[dataset_name] = {}
    data_tmp[dataset_name]['img_base_pth'] = img_base_pth
    data_tmp[dataset_name]['df_input'] = df_input
    data_tmp[dataset_name]['image_info_col'] = image_info_col
    data_tmp[dataset_name]['Qwen2.5-VL-7B-Instruct_local'] = df_pred_qwen_7b_local
    data_tmp[dataset_name]['Llama-3.2-11B-Vision-Instruct'] = df_pred_llama
    data_tmp[dataset_name]['Qwen2.5-VL-72B-Instruct'] = df_pred_qwen_72b
    data_tmp[dataset_name]['GPT-4o-mini'] = df_pred_gpt_4o
    data_tmp[dataset_name]['label'] = df_label
    data_tmp[dataset_name]['ft_llama'] = df_ft_llama
    data_tmp[dataset_name]['llava'] = df_llava
    data_tmp[dataset_name]['wo_figurative_pass'] = df_wo_figurative_pass
    data_tmp[dataset_name]['wo_figurative'] = df_wo_figurative
    data_tmp[dataset_name]['wo_expertize'] = df_wo_expertize
    data_tmp[dataset_name]['wo_planner'] = df_wo_planner
    data_tmp[dataset_name]['wo_planner_and_expertize'] = df_wo_planner_and_expertize
    
    
    ######################################
    dataset_name = 'HatReD_WOAH5_sampled'
    img_base_pth = dataset_base_pth + 'FHM-v1/data/img/'
    df_input = pd.read_csv(sample_base_pth + dataset_name + '.csv')
    image_info_col = 'img'

    df_pred_qwen_7b_local = pd.read_csv(res_base_pth + dataset_name + '/clean/Qwen2.5-VL-7B-Instruct_local-all.csv')
    #df_pred_qwen_7b_local = df_pred_qwen_7b_local.reset_index(drop=True)
    df_pred_llama = pd.read_csv(res_base_pth + dataset_name + '/clean/Llama-3.2-11B-Vision-Instruct-all.csv')
    #df_pred_llama = df_pred_llama.reset_index(drop=True)
    df_pred_qwen_72b = pd.read_csv(res_base_pth + dataset_name + '/clean/qwen2.5-vl-72b-instruct-all.csv')
    df_pred_gpt_4o = pd.read_csv(res_base_pth + dataset_name + '/clean/gpt-4o-mini-all.csv')
    df_label = pd.read_csv(res_base_pth + dataset_name + '/clean/manager-gpt-4o-mini-all.csv')
    df_ft_llama = pd.read_csv(res_base_pth + dataset_name + '/clean/ft-llama-all.csv')
    df_llava = pd.read_csv(res_base_pth + dataset_name + '/clean/llava-all.csv')
    df_wo_figurative_pass = pd.read_csv(res_base_pth + dataset_name + '/clean/wo_figurative_pass-qwen2.5-vl-72b-instruct-all.csv')
    df_wo_figurative = pd.read_csv(res_base_pth + dataset_name + '/clean/wo_figurative-qwen2.5-vl-72b-instruct-all.csv')
    df_wo_planner = pd.read_csv(res_base_pth + dataset_name + '/clean/wo_planner-qwen2.5-vl-72b-instruct-all.csv')
    df_wo_expertize = pd.read_csv(res_base_pth + dataset_name + '/clean/wo_expertize-qwen2.5-vl-72b-instruct-all.csv')
    df_wo_planner_and_expertize = pd.read_csv(res_base_pth + dataset_name + '/clean/wo_planner_and_expertize-qwen2.5-vl-72b-instruct-all.csv')

    #####################################
    data_tmp[dataset_name] = {}
    data_tmp[dataset_name]['img_base_pth'] = img_base_pth
    data_tmp[dataset_name]['df_input'] = df_input
    data_tmp[dataset_name]['image_info_col'] = image_info_col
    data_tmp[dataset_name]['Qwen2.5-VL-7B-Instruct_local'] = df_pred_qwen_7b_local
    data_tmp[dataset_name]['Llama-3.2-11B-Vision-Instruct'] = df_pred_llama
    data_tmp[dataset_name]['Qwen2.5-VL-72B-Instruct'] = df_pred_qwen_72b
    data_tmp[dataset_name]['GPT-4o-mini'] = df_pred_gpt_4o
    data_tmp[dataset_name]['label'] = df_label
    data_tmp[dataset_name]['ft_llama'] = df_ft_llama
    data_tmp[dataset_name]['llava'] = df_llava
    data_tmp[dataset_name]['wo_figurative_pass'] = df_wo_figurative_pass
    data_tmp[dataset_name]['wo_figurative'] = df_wo_figurative
    data_tmp[dataset_name]['wo_planner'] = df_wo_planner
    data_tmp[dataset_name]['wo_expertize'] = df_wo_expertize
    data_tmp[dataset_name]['wo_planner_and_expertize'] = df_wo_planner_and_expertize
    #####################################
    return data_tmp


def get_result_list(dataset_name, model_name, agent_name, topic, metric):
    if model_name == 'Llama-11B':
        model_name = 'Llama-3.2-11B-Vision-Instruct'
    elif model_name == 'Qwen-7B':
        model_name = 'Qwen2.5-VL-7B-Instruct_local'
    elif model_name == 'Qwen-72B':
        model_name = 'Qwen2.5-VL-72B-Instruct'
        
    df_res = pd.read_csv(res_base_pth + '{}/analyse/{}/{}.csv'.format(dataset_name,agent_name, model_name))
    # print(df_res[:3])
    res_list = []
    if agent_name in ['figurative', 'planner'] and topic == 'all' and metric in ['acc', 'f1', 'bert_F1']:
        #res_list = df_res[df_res[metric] != -1][metric].tolist()
        res_list = df_res[metric].tolist()
       
    elif agent_name == 'expertize' and topic == 'all' and metric in ['bert_F1']:
        res_list = df_res[metric].tolist()

    elif agent_name == 'orchestrator':
        if topic in ['sentiment', 'intention', 'intensity', 'attack_type'] and metric in ['acc', 'f1']:
            #res_list = df_res[df_res[metric_index + '_' + metric] != -1][metric_index + '_' + metric].tolist()
            res_list = df_res[topic + '_' + metric].tolist()
        elif topic == 'all' and metric == 'bert_F1':
            res_list = df_res['bert_F1'].tolist()
        elif topic == 'target_group' and metric == 'bert_F1':
            res_list = df_res[topic + '_' + 'bert_F1'].tolist()
        elif topic == 'reasoning' and metric == 'bert_F1':
            res_list = df_res[topic + '_' + 'bert_F1'].tolist()
        else:
            print('Wrong parameter !')
    else:
        print('Wrong parameter !')
    return res_list


# Optional: annotate with significance stars
def format_pval(p):
    if pd.isna(p): return '-'
    elif p < 0.001: return f".00***"
    elif p < 0.01: return f".00**"
    elif p < 0.05: return f".00*"
    else: return f"{p:.2f}"
    
    
def get_model_results(dataset_name, agent_name, topic, metric):
    model_results = {}
    for model_name in ['GPT-4o-mini', 'Qwen-72B',  'Qwen-7B', 'llava', 'Llama-11B', 'ft_llama', 'wo_figurative', 'wo_figurative_pass', 'wo_planner', 'wo_expertize','wo_planner_and_expertize']:
        # sample-level results
        res = get_result_list(dataset_name, model_name, agent_name, topic, metric)
        model_results[model_name] = res
    return model_results

def get_struct_metric_res(model_results):     
    # Compute mean and SE excluding -1
    summary = {}
    for model, accs in model_results.items():
        valid_accs = [acc for acc in accs if acc != -1]
        if valid_accs:
            summary[model] = {
                'mean': np.mean(valid_accs),
                'se': np.std(valid_accs, ddof=1) / np.sqrt(len(valid_accs))
            }
        else:
            summary[model] = {'mean': np.nan, 'se': np.nan}  # Handle models with all -1
            # Create new column with formatted "mean (se)"
    df_summary = pd.DataFrame.from_dict(summary, orient='index')
    df_summary.reset_index(inplace=True)
    df_summary.columns = ['model_name', 'mean', 'se']
    df_summary['format'] = df_summary.apply(
        lambda row: f"{row['mean']*100:.2f} ({row['se']*100:.2f})" if pd.notna(row['mean']) else '-',
        axis=1
    )
    return df_summary

def get_struct_pvalue_res(model_results):
    df = pd.DataFrame(model_results)
    df_clean = df.replace(-1, np.nan).dropna()

    # Perform paired t-tests for all model pairs
    models = df_clean.columns
    p_values = {}

    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m1, m2 = models[i], models[j]
            stat, p = ttest_rel(df_clean[m1], df_clean[m2])
            p_values[f"{m1} vs {m2}"] = p


    # Create DataFrame and add annotation column
    pval_df = pd.DataFrame.from_dict(p_values, orient='index', columns=['p-value'])
    pval_df.reset_index(inplace=True)
    pval_df.columns = ['model_name', 'p-value']
    pval_df['format'] = pval_df['p-value'].apply(format_pval)
    return pval_df

def get_struct_res_pvalue(dataset_name, agent_name, topic, metric):
    model_results = get_model_results(dataset_name, agent_name, topic, metric)
    df_summary = get_struct_metric_res(model_results)
    df_pvalue = get_struct_pvalue_res(model_results)
    return df_summary, df_pvalue