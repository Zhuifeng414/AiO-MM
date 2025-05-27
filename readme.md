# AiO-Meme: An All-in-One Multi-Agent Pipeline for Multifaceted Meme Understanding

This repository contains the full implementation of **AiO-Meme**, a unified three-stage pipeline grounded in figurative language understanding for comprehensive, multifaceted meme analysis: (1) Zero-shot Multifaceted CMU use a multi-agent framework, **AiO-MemeAgents**; (2) Automatic Annotation for curating a high-quality dataset **Multifacet-Meme**; (3) Agentic Distillation, which transfers agentic collaborative into a workflow, **AiO-LLaMAs**, consisting of fine-tuned student models.
Extensive experiments with 5 backbone models and 2 public datasets demonstrate the effectiveness and generalizability of our approach. 
<p align="center">
<img src="./pic/AgentsMeme.png" alt="Description" width="600"/>
</p>

---

## 📄 Tasks Covered

We address the following 8 tasks in our multi-agent system:
1. Figurative Language Understanding (T1)
2. Social Category Classification (T2)
3. Social Target Generation (T3)
4. Sentiment Classification (T4)
5. Intention Recognition (T5)
6. Intensity Prediction (T6)
7. Attack Type Classification (T7)
8. Explanation Generation (T8)

For detailed task definitions, refer to `Table 2` in our paper.

### Performance comparison by task between zero-shot AiO-MemeAgents with different backbones and the distilled AiO-LLaMAs.
<p align="center">
<img src="./pic/AiO_LLaMAs.png" alt="Description" width="600"/>
</p>

### How is figurative language used by meme creators in the context of multifaceted memes?
<p align="center">
<img src="./pic/figurative_usage.png" alt="Description" width="600"/>
</p>

---
## Quick Start With AiO-Meme


<summary>Run AiO-MemeAgents</summary>

```bash
echo "Running AiO-MemeAgents on MET-Meme_sampled..."
python -u runagent.py --model_name 'qwen2.5-vl-72b-instruct' --dataset_name 'MET-Meme_sampled' --mode all --exp_name whole_exp > ../log/MemeAgents_MET-Meme_qwen2.5-vl-72b-instruct.log 2>&1
```

<summary>Run Manager Agent</summary>

```bash
echo "Running Manager Agent on MET-Meme_sampled..."
python -u runagent.py --model_name 'gpt-4o-mini' --dataset_name 'MET-Meme_sampled' --mode all --exp_name manager_exp > ../log/ManagerAgent_MET-Meme_gpt-4o-mini.log 2>&1
```

<summary>Instruct-tune Aio-LLaMAs</summary>

```bash
bash ./Aio-LLaMAs/run_exp_bash_all.sh
```

<summary>Ablation Study</summary>

```bash
echo "Running wo_figurative on HatReD_WOAH5_sampled..."
python -u runagent.py --model_name 'qwen2.5-vl-72b-instruct' --dataset_name 'HatReD_WOAH5_sampled' --mode all --exp_name wo_figurative > ../log/ablation_wo_figurative_HatReD_WOAH5_qwen2.5-vl-72b-instruct_v2.log 2>&1 & disown
```

<summary>Human Evaluation</summary>

```bash
bash ./human_eval/run_human_eval.sh
```
---
## Project Structure

### `Multifaceted-Meme`
The datasets used in our experiments include both preprocessed unlabled samples and instruction-tuning responses.

### `AiO-MemeAgents`
Zero-shot Multifaceted CMU use a multi-agent framework

### `AiO-LLaMAs`
Agent distillation: fine-tuning and instruction tuning smaller LLMs to mimic manager-agent behavior.

### Others
- `human_eval`: 
Customized human annotation interface and evaluation protocol.

- `prompt`
Prompt templates and instructions for all agents and tasks.

- `llm_flask`
Flask-based deployment for running local MLLMs in an API-ready environment.

- `utils`



---

## 📖 Citation

> Coming soon — paper under submission.


