#!/bin/bash

for i in 0 1 2
do
    echo "Running fold_index $i..."
    
    python -u run_exp.py \
        --gpu_id '1' \
        --fold_index "$i" \
        --task_name 'Figurative' \
        > "../log/ft_g0_Figurative_fold${i}.log" 2>&1

    echo "Finished fold_index $i."
    
    sleep 2  # optional pause between runs
done

echo "All folds Figurative finished."

for i in 0 1 2
do
    echo "Running fold_index $i..."
    
    python -u run_exp.py \
        --gpu_id '1' \
        --fold_index "$i" \
        --task_name 'Planner' \
        > "../log/ft_g1_Planner_fold${i}.log" 2>&1

    echo "Finished fold_index $i."
    
    sleep 2  # optional pause between runs
done

echo "All folds Planner finished."

for i in 0 1 2
do
    echo "Running fold_index $i..."
    
    python -u run_exp.py \
        --gpu_id '1' \
        --fold_index "$i" \
        --task_name 'Experts' \
        > "../log/ft_g1_Experts_fold${i}.log" 2>&1

    echo "Finished fold_index $i."
    
    sleep 2  # optional pause between runs
done

echo "All folds Experts finished."

for i in 0 1 2
do
    echo "Running fold_index $i..."
    
    python -u run_exp.py \
        --gpu_id '1' \
        --fold_index "$i" \
        --task_name 'Orchestrator' \
        > "../log/ft_g2_Orchestrator_fold${i}.log" 2>&1

    echo "Finished fold_index $i."
    
    sleep 2  # optional pause between runs
done

echo "All folds Orchestrator finished."



