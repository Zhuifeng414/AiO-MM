# AiO-MemeAgents: A Unified Multi-Agent Framework for Multifaceted Meme Understanding

This repository contains the full implementation of **AiO-MemeAgents**, a unified multi-agent system for zero-shot, multi-task processing of multimodal memes. Our framework addresses eight key tasks in Computational Meme Understanding (CMU), grounded in figurative language analysis.

---

## 🔧 Project Structure

### 📁 `./app`
Main experimental pipeline for running AiO-MemeAgents on various CMU tasks.

### 📁 `./ft_llm`
Agent distillation: fine-tuning and instruction tuning smaller LLMs to mimic manager-agent behavior.

### 📁 `./human_eval`
Customized human annotation interface and evaluation protocol.

### 📁 `./llm_flask`
Flask-based deployment for running local MLLMs in an API-ready environment.

### 📁 `./prompt`
Prompt templates and instructions for all agents and tasks.

### 📁 `./dataset`
Datasets used in our experiments, including preprocessed samples and task-specific splits.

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

For detailed task definitions, refer to `Table 1` in our paper.

---

## 📖 Citation

> Coming soon — paper under submission.

---

Feel free to explore each module and reach out for collaboration or questions!
