#!/bin/bash

echo "Running wo_figurative on MET-Meme_sampled..."
python -u runagent.py --model_name 'qwen2.5-vl-72b-instruct' --dataset_name 'MET-Meme_sampled' --mode all --exp_name wo_figurative > ../log/ablation_wo_figurative_MET-Meme_qwen2.5-vl-72b-instruct.log 2>&1

echo "Running wo_planner on MET-Meme_sampled..."
python -u runagent.py --model_name 'qwen2.5-vl-72b-instruct' --dataset_name 'MET-Meme_sampled' --mode all --exp_name wo_planner > ../log/ablation_wo_planner_MET-Meme_qwen2.5-vl-72b-instruct.log 2>&1

echo "Running wo_planner_and_expertize on MET-Meme_sampled..."
python -u runagent.py --model_name 'qwen2.5-vl-72b-instruct' --dataset_name 'MET-Meme_sampled' --mode all --exp_name wo_planner_and_expertize > ../log/ablation_wo_planner_and_expertize_MET-Meme_qwen2.5-vl-72b-instruct.log 2>&1

echo "Running wo_figurative on HatReD_WOAH5_sampled..."
python -u runagent.py --model_name 'qwen2.5-vl-72b-instruct' --dataset_name 'HatReD_WOAH5_sampled' --mode all --exp_name wo_figurative > ../log/ablation_wo_figurative_HatReD_WOAH5_qwen2.5-vl-72b-instruct_v2.log 2>&1 & disown

echo "Running wo_planner on HatReD_WOAH5_sampled..."
python -u runagent.py --model_name 'qwen2.5-vl-72b-instruct' --dataset_name 'HatReD_WOAH5_sampled' --mode all --exp_name wo_planner > ../log/ablation_wo_planner_HatReD_WOAH5_qwen2.5-vl-72b-instruct.log 2>&1 

echo "Running wo_planner_and_expertize on HatReD_WOAH5_sampled..."
python -u runagent.py --model_name 'qwen2.5-vl-72b-instruct' --dataset_name 'HatReD_WOAH5_sampled' --mode all --exp_name wo_planner_and_expertize > ../log/ablation_wo_planner_and_expertize_HatReD_WOAH5_qwen2.5-vl-72b-instruct.log 2>&1

echo "All runs completed."
