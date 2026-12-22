import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# Set CUDA visibility (optional)
import torch
from flask import Flask, request, jsonify
from PIL import Image
# from transformers import MllamaForConditionalGeneration, AutoProcessor
from transformers import Qwen2_5_VLProcessor, Qwen2_5_VLForConditionalGeneration
import time 

# Model ID
model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

model =  Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, 
        torch_dtype=torch.bfloat16, 
        attn_implementation="flash_attention_2",
        device_map="auto",
        temperature=0.85
    )

processor = Qwen2_5_VLProcessor.from_pretrained(model_id)

# Initialize Flask App
app = Flask(__name__)

PROCESSING_FLAG = 0

@app.route("/generate", methods=["POST"])
def generate_response():
    global PROCESSING_FLAG
    PROCESSING_FLAG = 1
    try:
        # Get JSON data from request
        data = request.form
        sys_prompt = data.get("sys_prompt", "Provide a detailed response.")
        user_prompt = data.get("user_prompt", "Describe the image.")
        image_path = data.get("image_path", "Image.")
        #image = request.files.get("image")
        print('get image_path:', image_path)
        #print('sys_prompt:', sys_prompt)
        #print('user_prompt:', user_prompt)
        image = Image.open(image_path)
        
        messages = [
            {
            "role": "system",
            "content": sys_prompt.replace('image', 'picture')
            },
            {
            "role": "user",
            "content": [
                {
                "type": "text",
                "text": user_prompt.replace('image', 'picture') + '**output**'
                },
                {
                "image": image_path
                }
            ]
            }
        ]
        
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)
        
        # Generate Output
        output = model.generate(**inputs, max_new_tokens=400)
        res = processor.decode(output[0])
        PROCESSING_FLAG = 0
        # Return JSON Response
        if '<|im_start|>assistant' in res:
            res = res.split('<|im_start|>assistant')[1]
        print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), 'generate response:', res)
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
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5004
    app.run(host="0.0.0.0", port=port, debug=False)
