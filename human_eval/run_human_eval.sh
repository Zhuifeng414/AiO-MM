#!/bin/bash

source ~/anaconda3/etc/profile.d/conda.sh
conda activate AgentDistill

nohup python flask_data.py > ../log/v1/human_eval/flask_data.log 2>&1 & disown

nohup streamlit run st_meme_page.py --server.port 8082 > ../log/v1/human_eval/st_meme_page.log 2>&1 & disown
