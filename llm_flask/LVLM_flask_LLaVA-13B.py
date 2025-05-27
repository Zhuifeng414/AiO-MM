import sys 
# download the LLaVA project from https://github.com/haotian-liu/LLaVA
sys.path.append('your-path/llava_hf/LLaVA/llava')
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# Set CUDA visibility (optional)
import torch
from flask import Flask, request, jsonify
from PIL import Image
#from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path
from llava.eval.run_llava import eval_model
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token
from transformers.generation.streamers import TextIteratorStreamer
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from PIL import Image
from io import BytesIO
import time 
import requests


# Model ID
model_path = "liuhaotian/llava-v1.6-vicuna-13b"

tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path=model_path,
    model_base=None,
    model_name=get_model_name_from_path(model_path)
)

def load_image(image_file):
    if image_file.startswith('http') or image_file.startswith('https'):
        response = requests.get(image_file)
        image = Image.open(BytesIO(response.content)).convert('RGB')
    else:
        image = Image.open(image_file).convert('RGB')
    return image

# Initialize Flask App
app = Flask(__name__)

PROCESSING_FLAG = 0
MAX_TOKENS = 400
TEMP = 0.85
@app.route("/generate", methods=["POST"])
def generate_response():
    global PROCESSING_FLAG
    PROCESSING_FLAG = 1
    try:
        # Get JSON data from request
        data = request.form
        sys_prompt  = data.get("sys_prompt",  "Provide a detailed response.")
        user_prompt = data.get("user_prompt", "Describe the image.")
        image_path  = data.get("image_path",  "Image.")
        print('sys_prompt:', sys_prompt)
        print('user_prompt:', user_prompt)
        print('image_path:', image_path)

        image_data   = load_image(str(image_path))
        image_tensor = (
            image_processor.preprocess(image_data, return_tensors="pt")["pixel_values"]
            .half()
            .cuda()
        )
        # --------------------------------------------------------------------
        # 1. build the raw prompt string (with the IMAGE placeholder)
        # --------------------------------------------------------------------
        conv_mode = "llava_v1"
        conv      = conv_templates[conv_mode].copy()

        inp = f"{DEFAULT_IMAGE_TOKEN}\n{user_prompt}\n{sys_prompt}"
        conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        prompt_full = conv.get_prompt()                        # full text prompt

        # --------------------------------------------------------------------
        # 2. figure out how many tokens can stay
        # --------------------------------------------------------------------
        ctx_limit       = model.config.max_position_embeddings   # e.g. 2048
        max_new         = MAX_TOKENS                             # your generation budget
        allowed_prompt  = ctx_limit - max_new                    # room for prompt tokens

        ids = tokenizer(prompt_full, add_special_tokens=False)["input_ids"]
        # print('length of ids: ', len(ids), 'allowed:', allowed_prompt)
        if len(ids) > allowed_prompt:
            # print('short ids', len(ids), '>', allowed_prompt)
            # keep the <image> token and everything *after* it
            img_idx = ids.index(IMAGE_TOKEN_INDEX)               # first occurrence
            # left-trim so that total length == allowed_prompt
            keep_from = max(img_idx, len(ids) - allowed_prompt)
            ids = ids[keep_from:]
            # rebuild shorter prompt text
            prompt_trim = tokenizer.decode(ids, skip_special_tokens=False)
        else:
            prompt_trim = prompt_full

        # --------------------------------------------------------------------
        # 3. final tokenisation that LLaVA expects
        # --------------------------------------------------------------------
        input_ids = (
            tokenizer_image_token(
                prompt_trim,
                tokenizer,
                IMAGE_TOKEN_INDEX,
                return_tensors="pt"
            )
            .unsqueeze(0)
            .cuda()
        )
            
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str] 
        
        with torch.inference_mode():
            out = model.generate(
                    inputs=input_ids,
                    images=image_tensor,
                    do_sample=True,
                    temperature=TEMP,
                    top_p=1.0,
                    max_new_tokens=MAX_TOKENS,
                    use_cache=True,
                    return_dict_in_generate=True
                )
        
        gen_ids = out.sequences[:, :] 
        text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
        text = text.lstrip()
        if text.endswith(stop_str):
            text = text[:-len(stop_str)].rstrip() 
        
        res = text
        print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), 'generate response:', res)
        PROCESSING_FLAG = 0
        return jsonify({"response": res}), 200

    except Exception as e:
        PROCESSING_FLAG = 0
        print('Error: ', e)
        return jsonify({"error": str(e)}), 500
    
   
    
@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint to verify if the server is running."""
    if PROCESSING_FLAG == 0:
        return jsonify({"status": "OK", "processing": PROCESSING_FLAG}), 200
    else:
        return jsonify({"status": "Processing", "processing": PROCESSING_FLAG}), 202

if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5001
    app.run(host="0.0.0.0", port=port, debug=False)
