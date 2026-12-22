import streamlit as st
import requests
import pandas as pd
import numpy as np
import json
from PIL import Image
import os
import time

def js_to_df(input_js):
    input_df = pd.DataFrame(
        [(k, str(v)) for k, v in input_js.items()],
        columns=["Key", "Value"]
    )
    return input_df

def show_figurative(input_figurative):
    pass

st.set_page_config(layout="wide")
# --- Constants ---
port_num = 5005
URL_GET_DATA = "http://localhost:{}/get_data".format(port_num)
URL_GET_ANNOTATE = "http://localhost:{}/get_annotate".format(port_num)
URL_SAVE_ANNOTATE = "http://localhost:{}/save_annotation".format(port_num)
DATASETS = ['MET-Meme_sampled', 'HatReD_WOAH5_sampled']
MODELS = ['ft_llama', 'Qwen2.5-VL-7B-Instruct_local', 'Qwen2.5-VL-72B-Instruct', 'Llama-3.2-11B-Vision-Instruct', 'GPT-4o-mini']
annotate_keys = ['annotation_overall_pred', 'annotation_overall_label', 'annotation_figurative_pred', 'annotation_figurative_label', 'annotation_planner_pred', 'annotation_planner_label', 'annotation_expertize_pred', 'annotation_expertize_label']

# --- Session State Init ---
if 'index' not in st.session_state:
    st.session_state.index = 1
if 'name' not in st.session_state:
    st.session_state.name = 'Tom'
if 'annotations' not in st.session_state:
    st.session_state.annotations = {}
if 'trigger_rerun' not in st.session_state:
    st.session_state.trigger_rerun = False
    
def trigger_rerun():
    st.session_state.trigger_rerun = True  # flag to trigger rerun  

def save_annotations():
    annotations_to_save = {
        "name": st.session_state.name,
        "index": st.session_state.index,
        "dataset": dataset,
        "model": model,
        "annotations": {k: v for k, v in st.session_state.annotations.items() if k.startswith(f"annotation_")}
    }
    print(annotations_to_save)
    
    # Send POST request
    try:
        response = requests.post(URL_SAVE_ANNOTATE, json=annotations_to_save)
        if response.status_code == 200:
            st.success("✔️ Annotation saved to server.")
        else:
            st.error(f"❌ Failed to save annotation. Status: {response.status_code}")
    except Exception as e:
        st.error(f"❌ Error during save: {e}")

col_nav1, col_nav2, col_nav3, col_nav4 = st.columns([1, 1, 1, 1])

with col_nav1:
    st.session_state.name = st.text_input("Name", st.session_state.name)
    
with col_nav2:
    st.session_state.index = st.number_input("Index", min_value=1, step=1, value=st.session_state.index, on_change=trigger_rerun)
    
       
with col_nav3:
    dataset = st.selectbox(
        "Choose a dataset",
        ('MET-Meme_sampled', 'HatReD_WOAH5_sampled'),
        on_change=trigger_rerun
    )
    
with col_nav4:
    model = st.selectbox(
        "Choose a model",
        ('ft_llama', 'Qwen2.5-VL-7B-Instruct_local', 'Qwen2.5-VL-72B-Instruct', 'Llama-3.2-11B-Vision-Instruct', 'GPT-4o-mini'),
        on_change=trigger_rerun
    )

# --- Get Data From API ---
params = {
    "name": st.session_state.name,
    "index": st.session_state.index,
    "dataset": dataset,
    "model": model
}
data_response = requests.get(URL_GET_DATA, params=params)  # Replace with real API call
data = data_response.json() if data_response.status_code == 200 else {}
annotate_response = requests.get(URL_GET_ANNOTATE, params=params)  # Replace with real API call
annotate = annotate_response.json() if annotate_response.status_code == 200 else {}
print('annotate: ', annotate)
for key in annotate_keys:
    if key in annotate:
        st.session_state.annotations[key] = annotate[key]

img_path = data.get("img_path", "")
meme_text = data.get("meme_text", "")
bg_info = data.get("bg_info", {})

pred_label_pairs = {
    "overall": (data.get("pred_overall", {}), data.get("label_overall", {})),
    "figurative": (data.get("pred_figurative", {}), data.get("label_figurative", {})),
    "planner": (data.get("pred_planner", {}), data.get("label_planner", {})),
    "expertize": (data.get("pred_expertize", []), data.get("label_expertize", [])),
}

col_l1, col_l2, col_l3 = st.columns([2, 3, 3])
# --- Left Column: Show image, text, and background info ---
with col_l1:
    if os.path.exists(img_path):
        st.image(Image.open(img_path), caption=meme_text)
    else:
        st.markdown(f"**Meme Text:** {meme_text}")
    st.markdown("**Background Information:**")
    
    df_bg = js_to_df(bg_info)
    st.dataframe(df_bg, use_container_width=True, hide_index=True)
    #st.json(bg_info)

#for section, (pred, label) in pred_label_pairs.items():
section = 'overall'
pred, label = pred_label_pairs[section]

with col_l2:
    key_pred = f"annotation_{section}_pred"
    if key_pred not in st.session_state.annotations:
        st.session_state.annotations[key_pred] = "Y"
    st.session_state.annotations[key_pred] = st.radio("**{} Pred OK?**".format(section.capitalize()), ["Y", "N"], key=key_pred, index=0 if st.session_state.annotations[key_pred]=="Y" else 1, horizontal=True, label_visibility='visible')
    if model == 'Qwen2.5-VL-7B-Instruct_local':
        pred = eval(pred.replace('```<|im_end|>', '').replace('```json', ''))
    if isinstance(pred, dict) or isinstance(pred, list):
        # st.json(pred)
        df_pred = js_to_df(pred)
        
        desired_order = [
            "dominant_target_group",
            "overall_sentiment",
            "overall_intention",
            "overall_intensity",
            "overall_attack_type",
            "summary_reasoning"
        ]

        # Reorder the dataframe based on the desired key order
        df_pred = df_pred.set_index('Key').reindex(desired_order).reset_index()
        #st.table(df_pred)
        st.dataframe(df_pred, use_container_width=True, hide_index=True)
    else:
        st.write(pred)
        
with col_l3: 
    key_label = f"annotation_{section}_label"
    if key_label not in st.session_state.annotations:
        st.session_state.annotations[key_label] = "Y"
    st.session_state.annotations[key_label] = st.radio("**{} Label OK?**".format(section.capitalize()), ["Y", "N"], key=key_label, index=0 if st.session_state.annotations[key_label]=="Y" else 1, horizontal=True, label_visibility='visible')
        
    if isinstance(label, dict) or isinstance(label, list):
        df_label = js_to_df(label)
        desired_order = [
            "dominant_target_group",
            "overall_sentiment",
            "overall_intention",
            "overall_intensity",
            "overall_attack_type",
            "summary_reasoning"
        ]

        # Reorder the dataframe based on the desired key order
        df_label = df_label.set_index('Key').reindex(desired_order).reset_index()
        st.dataframe(df_label, use_container_width=True, hide_index=True)
        #st.table(df_label)
        #st.json(label)
    else:
        st.write(label)
    
## Figurative Section       
section = 'figurative'
pred, label = pred_label_pairs[section]
with col_l2:
    key_pred = f"annotation_{section}_pred"
    if key_pred not in st.session_state.annotations:
        st.session_state.annotations[key_pred] = "Y"
    st.session_state.annotations[key_pred] = st.radio("**{} Pred OK?**".format(section.capitalize()), ["Y", "N"], key=key_pred, index=0 if st.session_state.annotations[key_pred]=="Y" else 1, horizontal=True, label_visibility='visible')
    if model == 'Qwen2.5-VL-7B-Instruct_local':
        pred = eval(pred.replace('```<|im_end|>', '').replace('```json', ''))
    if isinstance(pred, dict) or isinstance(pred, list):
        st.json(pred)
    else:
        st.write(pred)
        
with col_l3: 
    
    key_label = f"annotation_{section}_label"
    if key_label not in st.session_state.annotations:
        st.session_state.annotations[key_label] = "Y"
    st.session_state.annotations[key_label] = st.radio("**{} Label OK?**".format(section.capitalize()), ["Y", "N"], key=key_label, index=0 if st.session_state.annotations[key_label]=="Y" else 1, horizontal=True, label_visibility='visible')
    #label = label['figurative_expressions']
    if isinstance(label, dict) or isinstance(label, list):
        st.json(label)
    else:
        st.write(label)
        
## Planner Section   
section = 'planner'
pred, label = pred_label_pairs[section]
with col_l2:
    key_pred = f"annotation_{section}_pred"
    if key_pred not in st.session_state.annotations:
        st.session_state.annotations[key_pred] = "Y"
    st.session_state.annotations[key_pred] = st.radio("**{} Pred OK?**".format(section.capitalize()), ["Y", "N"], key=key_pred, index=0 if st.session_state.annotations[key_pred]=="Y" else 1, horizontal=True, label_visibility='visible')
    
    if isinstance(pred, dict) or isinstance(pred, list):
        df_pred = js_to_df(pred)
        st.dataframe(df_pred, use_container_width=True, hide_index=True)
    else:
        st.write(pred)
        
with col_l3: 
    
    key_label = f"annotation_{section}_label"
    if key_label not in st.session_state.annotations:
        st.session_state.annotations[key_label] = "Y"
    st.session_state.annotations[key_label] = st.radio("**{} Label OK?**".format(section.capitalize()), ["Y", "N"], key=key_label, index=0 if st.session_state.annotations[key_label]=="Y" else 1, horizontal=True, label_visibility='visible')
        
    if isinstance(label, dict) or isinstance(label, list):
        df_label = js_to_df(label)
        st.dataframe(df_label, use_container_width=True, hide_index=True)
    else:
        st.write(label)
              
## Expertize Section   
section = 'expertize'
pred, label = pred_label_pairs[section]
with col_l2:
    key_pred = f"annotation_{section}_pred"
    if key_pred not in st.session_state.annotations:
        st.session_state.annotations[key_pred] = "Y"
    st.session_state.annotations[key_pred] = st.radio("**{} Pred OK?**".format(section.capitalize()), ["Y", "N"], key=key_pred, index=0 if st.session_state.annotations[key_pred]=="Y" else 1, horizontal=True, label_visibility='visible')
    
    if isinstance(pred, dict) or isinstance(pred, list):
        st.json(pred)
    else:
        st.write(pred)
        
with col_l3: 
    
    key_label = f"annotation_{section}_label"
    if key_label not in st.session_state.annotations:
        st.session_state.annotations[key_label] = "Y"
    st.session_state.annotations[key_label] = st.radio("**{} Label OK?**".format(section.capitalize()), ["Y", "N"], key=key_label, index=0 if st.session_state.annotations[key_label]=="Y" else 1, horizontal=True, label_visibility='visible')
        
    if isinstance(label, dict) or isinstance(label, list):
        st.json(label)
    else:
        st.write(label)
   
st.markdown("---")
# --- Navigation Buttons ---
col_nav1, _, col_nav2 = st.columns([1, 2, 1])
with col_nav1:
    if st.button("Pre"):
        save_annotations()
        time.sleep(0.8)
        st.session_state.index = max(1, st.session_state.index - 1)
        trigger_rerun()
with col_nav2:
    if st.button("Next"):
        save_annotations()
        time.sleep(0.8)
        st.session_state.index += 1
        trigger_rerun()
        
    # --- Store annotation (example: send to API or save locally) ---
    #if st.button("Submit Annotations"):
    #    save_annotations()
 

# rerun       
# Do the rerun safely outside the callback
if st.session_state.trigger_rerun:
    for key in annotate_keys:
        if key in st.session_state.annotations:
            del st.session_state.annotations[key]
    st.session_state.trigger_rerun = False
    st.rerun()
         


