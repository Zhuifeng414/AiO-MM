import os 
import json 
import time
import pandas as pd 
from flask import Flask, request, jsonify

root_pth = 'xxx'
sample_base_pth = root_pth + 'sample_v1/'
res_base_pth = root_pth + 'code/res_v1/'
prompt_base_pth = root_pth + 'code/prompt/'
dataset_base_pth = root_pth + 'dataset/'
dataset_name = 'HatReD_WOAH5_sampled'
# dataset_name = 'MET-Meme_sampled'

data_tmp = {}
# if dataset_name == 'MET-Meme_sampled':
dataset_name = 'MET-Meme_sampled'

img_base_pth = dataset_base_pth + 'MET-Meme/data/v2/Eimages/Eimages/Eimages/'
df_input = pd.read_csv(sample_base_pth + dataset_name + '.csv')
image_info_col = 'file_name'

df_pred_qwen_7b_localfirst = pd.read_csv(res_base_pth + dataset_name + '/orig/Qwen2.5-VL-7B-Instruct_local-allfirst.csv')
df_pred_qwen_7b_locallast = pd.read_csv(res_base_pth + dataset_name + '/orig/Qwen2.5-VL-7B-Instruct_local-alllast.csv')
df_pred_qwen_7b_local = pd.concat([df_pred_qwen_7b_localfirst, df_pred_qwen_7b_locallast])
#df_pred_qwen_7b_local = df_pred_qwen_7b_local.reset_index(drop=True)

df_pred_llamafirst = pd.read_csv(res_base_pth + dataset_name + '/orig/Llama-3.2-11B-Vision-Instruct-allfirst.csv')
df_pred_llamalast = pd.read_csv(res_base_pth + dataset_name + '/orig/Llama-3.2-11B-Vision-Instruct-alllast.csv')
df_pred_llama = pd.concat([df_pred_llamafirst, df_pred_llamalast])
#df_pred_llama = df_pred_llama.reset_index(drop=True)

df_pred_qwen_72b = pd.read_csv(res_base_pth + dataset_name + '/orig/qwen2.5-vl-72b-instruct-all.csv')
df_pred_gpt_4o = pd.read_csv(res_base_pth + dataset_name + '/orig/gpt-4o-mini-all.csv')
df_label = pd.read_csv(res_base_pth + dataset_name + '/orig/manager-gpt-4o-mini-all.csv')

## ft-llama
df_ft_llama_all = []
for fold_index in [0, 1, 2]:
    ft_llama_pth = res_base_pth + '/ft_2epoch/fold_{}/pred/team_predict.csv'.format(fold_index)
    df_ft_llama_all.append(pd.read_csv(ft_llama_pth))
df_ft_llama_all = pd.concat(df_ft_llama_all)
df_ft_llama_all = df_ft_llama_all.reset_index(drop=True)
df_ft_llama = df_ft_llama_all[df_ft_llama_all['source'] == 'MET-Meme'].reset_index(drop=True)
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

dataset_name = 'HatReD_WOAH5_sampled'
img_base_pth = dataset_base_pth + 'FHM-v1/data/img/'
df_input = pd.read_csv(sample_base_pth + dataset_name + '.csv')
image_info_col = 'img'

df_pred_qwen_7b_local = pd.read_csv(res_base_pth + dataset_name + '/orig/Qwen2.5-VL-7B-Instruct_local-all.csv')
df_pred_llama = pd.read_csv(res_base_pth + dataset_name + '/orig/Llama-3.2-11B-Vision-Instruct-all.csv')
df_pred_qwen_72b = pd.read_csv(res_base_pth + dataset_name + '/orig/qwen2.5-vl-72b-instruct-all.csv')
df_pred_gpt_4o = pd.read_csv(res_base_pth + dataset_name + '/orig/gpt-4o-mini-all.csv')
df_label = pd.read_csv(res_base_pth + dataset_name + '/orig/manager-gpt-4o-mini-all.csv')
df_ft_llama = df_ft_llama_all[df_ft_llama_all['source'] == 'HatReD'].reset_index(drop=True)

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
#####################################

annotate_df = pd.read_csv(res_base_pth + 'annotate/human_eval.csv')
## Input: dataset_name, model_name, index 
## Output: img_path, backgorund info, result from model, result from label 

def get_bg_info(data_tmp, dataset_name, img_index):
    df_input = data_tmp[dataset_name]['df_input']
    image_info_col = data_tmp[dataset_name]['image_info_col']
    img_base_pth = data_tmp[dataset_name]['img_base_pth']
    img_info = df_input.iloc[img_index][image_info_col]
    img_pth = img_base_pth + img_info
    meme_text = df_input.iloc[img_index]['text']
    
    if dataset_name == 'MET-Meme_sampled': 
        background_info = {
                #'meme text': meme_text,
                'sentiment category': df_input.iloc[img_index]['sentiment category'][2:-1],
                'sentiment intensity': df_input.iloc[img_index]['sentiment degree'][2:-1],
                'intention': df_input.iloc[img_index]['intention detection'][2:-1],
                'metaphor occurrence':  str(int(df_input.iloc[img_index]['metaphor occurrence'])),  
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
    return background_info

def get_js(input_text):
    cleaned = input_text.strip('```json').strip('```').strip('```<|im_end|>').strip()
    try:
        parsed_json = json.loads(cleaned)
    except:
        return cleaned
    return parsed_json

def get_pred_label(data_tmp, dataset_name, model_name, index):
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
    
    res = {}
    res['pred_figurative'] = get_js(pred_figurative)
    res['pred_planner'] = get_js(pred_planner)
    if model_name == 'ft_llama':
        res['pred_expertize'] = [get_js(item) for item in eval(pred_expertize)]
    else:   
        res['pred_expertize'] = [get_js(item) for item in eval(pred_expertize)[0]]
    res['pred_overall'] = get_js(pred_orchestrator)
    res['label_figurative'] = get_js(label_figurative)
    res['label_planner'] = get_js(label_planner)
    res['label_expertize'] = [get_js(item) for item in eval(label_expertize)[0]] 
    res['label_overall'] = get_js(label_orchestrator)   

    return img_pth, meme_text, res

def get_existing_annotation(df, name, dataset_name, img_index, model_name):
    matched = df[
        (df['name'] == name) &
        (df['dataset_name'] == dataset_name) &
        (df['img_index'] == img_index) &
        (df['model_name'] == model_name)
    ]
    return matched if not matched.empty else None

app = Flask(__name__)
@app.route('/get_data', methods=['GET'])
def get_data():
    print(request.args)
    name = request.args.get('name')
    index = int(request.args.get('index'))
    dataset_name = request.args.get('dataset')
    model_name = request.args.get('model')

    # Get background info
    bg_info = get_bg_info(data_tmp, dataset_name, index)

    # Get image path, meme text, predictions and labels
    img_pth, meme_text, res = get_pred_label(
        data_tmp, dataset_name, model_name, index
    )
    
    result = {
        "img_path": img_pth,
        "meme_text": meme_text,
        "bg_info": bg_info,
        "pred_figurative": res['pred_figurative'],
        "pred_planner": res['pred_planner'],
        "pred_expertize": res['pred_expertize'],
        "pred_overall": res['pred_overall'],
        "label_figurative": res['label_figurative'],
        "label_planner": res['label_planner'],
        "label_expertize": res['label_expertize'],
        "label_overall": res['label_overall']
    }
    # print('result:', result)
    return jsonify(result)

@app.route('/get_annotate', methods=['GET'])
def get_annotate():
    name = request.args.get('name')
    img_index = int(request.args.get('index'))
    dataset_name = request.args.get('dataset')
    model_name = request.args.get('model')
    
    annotate_status = {}
    ext_model = get_existing_annotation(annotate_df, name, dataset_name, img_index, model_name)
    model_name = 'label'
    ext_label = get_existing_annotation(annotate_df, name, dataset_name, img_index, model_name)
    if ext_model is not None:
        annotate_status['annotation_overall_pred'] = ext_model['overall'].values[0]
        annotate_status['annotation_figurative_pred'] = ext_model['figurative'].values[0]
        annotate_status['annotation_planner_pred'] = ext_model['planner'].values[0]
        annotate_status['annotation_expertize_pred'] = ext_model['expertize'].values[0]

    if ext_label is not None:
        annotate_status['annotation_overall_label'] = ext_label['overall'].values[0]
        annotate_status['annotation_figurative_label'] = ext_label['figurative'].values[0]
        annotate_status['annotation_planner_label'] = ext_label['planner'].values[0]
        annotate_status['annotation_expertize_label'] = ext_label['expertize'].values[0]
        
    return jsonify(annotate_status)


@app.route('/save_annotation', methods=['POST'])
def save_annotation():
    
    annotate_df = pd.read_csv(res_base_pth + 'annotate/human_eval.csv')
    
    data = request.json
    print("✅ Received annotation data:", data)

    # Construct a unique filename using name + index + dataset + model
    name = data.get("name", "unknown")
    img_index = int(data.get("index", "0"))
    dataset_name = data.get("dataset", "unknown_dataset")
    model_name = data.get("model", "unknown_model")
    annotations = data.get("annotations", {})
    print(data)
    
    model_record = {
        "name": name,
        "dataset_name": dataset_name,
        "img_index": img_index,
        "model_name": model_name,
        "overall": annotations.get("annotation_overall_pred", ""),
        "figurative": annotations.get("annotation_figurative_pred", ""),
        "planner": annotations.get("annotation_planner_pred", ""),
        "expertize": annotations.get("annotation_expertize_pred", "")
    }
    
    label_record = {
        "name": name,
        "dataset_name": dataset_name,
        "img_index": img_index,
        "model_name": 'label',
        "overall": annotations.get("annotation_overall_label", ""),
        "figurative": annotations.get("annotation_figurative_label", ""),
        "planner": annotations.get("annotation_planner_label", ""),
        "expertize": annotations.get("annotation_expertize_label", "")
    }
    
    ext_model = get_existing_annotation(annotate_df, name, dataset_name, img_index, model_name)
    
    if ext_model is not None:
        if len(ext_model) == 1:
            match_index = ext_model.index[0]
            annotate_df.loc[match_index] = model_record
        elif len(ext_model) > 1:
            print('error: more than 1 model')
    else:
        annotate_df.loc[len(annotate_df)] = list(model_record.values())
        #annotate_df = annotate_df.append(model_record, ignore_index=True)
        
    ext_label = get_existing_annotation(annotate_df, name, dataset_name, img_index, 'label')
    if ext_label is not None:
        if len(ext_label) == 1:
            match_index = ext_label.index[0]
            annotate_df.loc[match_index] = label_record
        elif len(ext_label) >1:
            print('error: more than 1 label')
    else:
        annotate_df.loc[len(annotate_df)] = list(label_record.values())
    # Save the updated DataFrame to CSV
    annotate_df.to_csv(res_base_pth + 'annotate/human_eval.csv', index=False)
    print("✅ Annotation saved successfully.")
    
    return jsonify({"status": "success", "message": "Annotation saved successfully."}), 200
        


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5005, debug=True)