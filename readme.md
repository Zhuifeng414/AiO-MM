# AiO-MM: Agentic Decomposition and Distillation for Multifaceted Multimodal Content Understanding

This repository contains the codebase for **AiO-MM**, our three-stage framework for **multifaceted multimodal content understanding**, instantiated on internet memes as a challenging testbed. The framework unifies:

1. **MMAgents**: a zero-shot mixture-of-agent framework for culture-sensitive multimodal social content analysis
2. **Human-AI Annotation**: a collaborative pipeline for building the **Multifacet-MM** dataset
3. **Agentic Distillation**: distilling structured multi-agent reasoning into an efficient student model

AiO-MM studies meme understanding across **eight tasks** spanning figurative, emotional, and social-harm dimensions:

- `T1` Figurative language
- `T2` Social category
- `T3` Social target
- `T4` Sentiment
- `T5` Intention
- `T6` Intensity
- `T7` Attack type
- `T8` Explanation

Experiments in the current paper show that **MMAgents** achieves strong zero-shot performance on both **HatReD** and **MET-Meme**, while the distilled **AiO-MM** student model retains competitive performance at much lower deployment cost.

![AgentsMeme](./pic/AgentsMemeRL.png)

---

## Framework Overview

### Stage 1: MMAgents
MMAgents is a mixture-of-agent framework for culture-sensitive multimodal social content analysis. It decomposes meme understanding into four interpretable components:

- **Figurative Agent**: identifies figurative expressions that help reveal implicit meme meaning
- **Router**: selects relevant social categories for downstream analysis
- **Experts Group**: performs category-specific analysis for harmful and social-harm-related dimensions
- **Orchestrator**: aggregates all agent outputs into a unified structured report

### Stage 2: Human-AI Annotation
To build a unified dataset across all eight tasks, we use:

- **Two MMAgents teams** with different backbone models
- A **Manager Agent** that synthesizes both teams' outputs with background label information from source datasets
- **Human verification** to resolve conflicts, remove low-quality outputs, and add new labels when needed

This process produces **Multifacet-MM**, a high-quality multi-task dataset covering 3,300 memes and 26,400 task-sample pairs.

### Stage 3: Agentic Distillation
We distill the structured reasoning of the full agentic pipeline into a compact student model through:

- **Reasoning SFT warm start** on reasoning chains derived from Multifacet-MM
- **GRPO-style optimization** with rubric-based and gold-alignment rewards
- A **learnable skills library** based on MemeCLIP for selected classification tasks

---

## Main Results

- **MMAgents** reaches average scores of up to **74.93%** on HatReD and **77.05%** on MET-Meme with strong backbone models
- It outperforms few-shot CoT prompting with the same backbone by up to **15.0 points**
- The distilled **AiO-MM** student model remains competitive while substantially reducing inference cost compared with large multi-agent pipelines

### Performance comparison between zero-shot MMAgents and the distilled AiO-MM student

![AiO-MM](./pic/Table3.png)

### Figurative language usage in multifaceted memes

![figurative_usage](./pic/figurative_usage.png)

---

## Repository Naming Note

The current paper uses the names **AiO-MM**, **MMAgents**, and **Multifacet-MM**.  
Some repository folders or scripts may still use earlier project names such as **AiO-Meme**, **AiO-MMAgents**, **AiO-MemeAgents**, **AiO-LLaMAs**, or **Multifacet-Meme**. These refer to the same project lineage.

---

## Quick Start

### 1. Prepare the data

Download the sampled image files used by the released examples:

`https://osf.io/yhekw/?view_only=8c430b4a05fc4667bdc9de124383f17e`

### 2. Run MMAgents

```bash
python -u runagent.py \
  --model_name 'qwen2.5-vl-72b-instruct' \
  --dataset_name 'MET-Meme_sampled' \
  --mode all \
  --exp_name whole_exp \
  > ../log/MemeAgents_MET-Meme_qwen2.5-vl-72b-instruct.log 2>&1
```

### 3. Run the Manager Agent for Human-AI annotation

```bash
python -u runagent.py \
  --model_name 'gpt-4o-mini' \
  --dataset_name 'MET-Meme_sampled' \
  --mode all \
  --exp_name manager_exp \
  > ../log/ManagerAgent_MET-Meme_gpt-4o-mini.log 2>&1
```

### 4. Run Agentic Distillation

```bash
bash ./AiO-LLaMAs/run_exp_bash_all.sh
```

### 5. Run the ablation study

```bash
python -u runagent.py \
  --model_name 'qwen2.5-vl-72b-instruct' \
  --dataset_name 'HatReD_WOAH5_sampled' \
  --mode all \
  --exp_name wo_figurative \
  > ../log/ablation_wo_figurative_HatReD_WOAH5_qwen2.5-vl-72b-instruct_v2.log 2>&1
```

### 6. Run human evaluation

```bash
bash ./human_eval/run_human_eval.sh
```

---

## Project Structure

### `Multifacet-MM`
Data resources used in this project, including sampled inputs, intermediate annotations, and instruction-tuning data derived from the Human-AI annotation pipeline.

### `AiO-MMAgents`
Implementation of MMAgents, the zero-shot mixture-of-agent pipeline, including the Figurative Agent, Router, Experts Group, and Orchestrator.

### `AiO-LLaMAs`
Training and inference code for the distilled student models, including reasoning SFT and agentic optimization.

### `human_eval`
Human verification and evaluation tools used for dataset quality control and independent assessment.

### `prompt`
Prompt templates for MMAgents, the Manager Agent, and related baselines.

### `llm_flask`
Flask-based serving utilities for locally hosted multimodal backbone models.

### `utils`
General utilities for data processing, evaluation, and experiment management.

---

## Citation

If you use this repository, please cite the current paper:

```bibtex
@inproceedings{wang2027aiomm,
  title={AiO-MM: Agentic Decomposition and Distillation for Multifaceted Multimodal Content Understanding},
  author={Wang, Lei and West, Michael and Rustamova, Sanobar and Chen, Zhijia and Dragut, Eduard},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
