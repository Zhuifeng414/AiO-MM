import os
import torch
import time
import pandas as pd 
from PIL import Image
from unsloth import FastVisionModel # 
from unsloth import is_bf16_supported
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig
from transformers import TextStreamer

class FT_llama:
    def __init__(self):
        model, tokenizer = FastVisionModel.from_pretrained(
                    "unsloth/Llama-3.2-11B-Vision-Instruct",
                    load_in_4bit = False, # Use 4bit to reduce memory use. False for 16bit LoRA.
                    use_gradient_checkpointing = "unsloth", # True or "unsloth" for long context
                )
        
        self.model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers     = False, # False if not finetuning vision layers
            finetune_language_layers   = True, # False if not finetuning language layers
            finetune_attention_modules = True, # False if not finetuning attention layers
            finetune_mlp_modules       = True, # False if not finetuning MLP layers

            r = 16,           # The larger, the higher the accuracy, but might overfit
            lora_alpha = 16,  # Recommended alpha == r at least
            lora_dropout = 0,
            bias = "none",
            random_state = 414,
            use_rslora = False,  # We support rank stabilized LoRA
            loftq_config = None, # And LoftQ
            # target_modules = "all-linear", # Optional now! Can specify a list if needed
        )
        
        self.tokenizer = tokenizer

        FastVisionModel.for_training(self.model) # Enable for training!

    def train_with_lora(self, converted_dataset, output_dir):
        trainer = SFTTrainer(
            model = self.model,
            tokenizer = self.tokenizer,
            data_collator = UnslothVisionDataCollator(self.model, self.tokenizer), # Must use!
            train_dataset = converted_dataset,
            args = SFTConfig(
                per_device_train_batch_size = 2,
                gradient_accumulation_steps = 4,
                warmup_steps = 5,
                # max_steps = 2,
                num_train_epochs = 2, # Set this instead of max_steps for full training runs
                learning_rate = 2e-4,
                fp16 = not is_bf16_supported(),
                bf16 = is_bf16_supported(),
                logging_steps = 1,
                optim = "adamw_8bit",
                weight_decay = 0.01,
                lr_scheduler_type = "linear",
                seed = 3407,
                output_dir = "outputs",
                report_to = "none",     # For Weights and Biases

                # You MUST put the below items for vision finetuning:
                remove_unused_columns = False,
                dataset_text_field = "",
                dataset_kwargs = {"skip_prepare_dataset": True},
                dataset_num_proc = 4,
                max_seq_length = 2048,
            ),
        )

        trainer_stats = trainer.train()
        #if os.dir.exist(output_dir + "/lora_model"):
        if os.path.exists(output_dir + "/lora_model"):
            pass 
        else:
            os.makedirs(output_dir + "/lora_model", exist_ok=True)
        self.model.save_pretrained(output_dir + "/lora_model") # Local saving
        self.tokenizer.save_pretrained(output_dir + "/lora_model")
        print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), "Model saved to", output_dir + "/lora_model")
    
        
class Inference_FT_llama:
    def __init__(self, lora_path):
        print('Loading model from:', lora_path)
        self.model, self.tokenizer = FastVisionModel.from_pretrained(
        model_name = lora_path, # YOUR MODEL YOU USED FOR TRAINING
        load_in_4bit = False, # Set to False for 16bit LoRA
        )
        FastVisionModel.for_inference(self.model) # Enable for inference!
        self.text_streamer = TextStreamer(self.tokenizer, skip_prompt = True)
        return 
        
    def predict(self, instruction, image_path, temperature=1.0, max_new_tokens=400):
        meme_image = Image.open(image_path)
        messages = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": instruction}
            ]}
        ]
        input_text = self.tokenizer.apply_chat_template(messages, add_generation_prompt = True)
        inputs = self.tokenizer(
            meme_image,
            input_text,
            add_special_tokens = False,
            return_tensors = "pt",
        ).to("cuda")
        output_tokens = self.model.generate(**inputs,
                                     #streamer = self.text_streamer,      
                                     max_new_tokens = max_new_tokens,
                                     use_cache = True, 
                                     temperature = temperature,
                                     min_p = 0.1)
        prompt_length = inputs['input_ids'].shape[1]
        generated_text = self.tokenizer.decode(output_tokens[0][prompt_length:], skip_special_tokens=True)
        return generated_text