# AiO-Meme: An All-in-One Multi-Agent Pipeline for Multifaceted Meme Understanding

This repository contains the full implementation of **AiO-Meme**, a unified three-stage pipeline grounded in figurative language understanding for comprehensive, multifaceted meme analysis: (1) Zero-shot Multifaceted CMU use a multi-agent framework, **AiO-MemeAgents**; (2) Automatic Annotation for curating a high-quality dataset **Multifacet-Meme**; (3) Agentic Distillation, which transfers agentic collaborative into a workflow, **AiO-LLaMAs**, consisting of fine-tuned student models.
Extensive experiments with 5 backbone models and 2 public datasets demonstrate the effectiveness and generalizability of our approach. 

![AgentsMeme](./pic/AgentsMemeRL.png)

---

### Performance comparison by task between zero-shot AiO-MemeAgents with different backbones and the distilled AiO-LLaMAs.

![AiO_LLaMAs](./pic/AiO_LLaMAs.png)

### How is figurative language used by meme creators in the context of multifaceted memes?
![figurative_usage](./pic/figurative_usage.png)

---
## Quick Start With AiO-Meme

#### Download image files https://osf.io/yhekw/?view_only=8c430b4a05fc4667bdc9de124383f17e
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

### `Multifacet-Meme`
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


