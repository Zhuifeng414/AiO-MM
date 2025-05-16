import os
import json
import time
import base64
import requests
import PIL.Image
import mimetypes
from openai import OpenAI
MAX_TOKENS = 400
TEMP = 0.85
# Function to encode the image
def encode_image(image_path):
  with open(image_path, "rb") as image_file:
    return base64.b64encode(image_file.read()).decode('utf-8')

class LVLM_lib:
    def __init__(self, key_file_path, model_name, max_tokens=MAX_TOKENS, temperature = TEMP, server_port=None):
        self.key_file_path = key_file_path
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.server_port = server_port
        if len(self.key_file_path) > 0:
            with open(self.key_file_path) as f:
                self.api_key_data = json.load(f)
            
    def get_image_info(self, image_path):
        mime_type, _ = mimetypes.guess_type(image_path)
        if mime_type and not mime_type.startswith('image'):
            print('image type error! ', image_path)    
            return
        PIL_img = PIL.Image.open(image_path)
        base64_image = encode_image(image_path)
        return mime_type, PIL_img, base64_image
    
    def get_response_with_deepseek_v3_fireworks(self, sys_prompt, user_prompt, image_path, max_tokens, temperature):
        if self.model_name not in ['deepseek-v3-fireworks']:
            print('model_type error! now the value is: ', self.model_name)
            return 
        
        mime_type, PIL_img, base64_image = self.get_image_info(image_path)
        
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key_data['DeepSeek-V3-fireworks']}"
            }
            
        payload = {
            "model": 'accounts/fireworks/models/deepseek-v3-0324', 
            "top_p": 1,
            "top_k": 40,
            "presence_penalty": 0,
            "frequency_penalty": 0,
            "messages": [
            {
                "role": "user",
                "content": [
                {
                    "type": "text",
                    "text": sys_prompt + '\n' + user_prompt
                },
                {
                    "type": "image_url",
                    "image_url": {
                    "url": f"data:{mime_type};base64,{base64_image}#transform=inline" # f'data:{mime_type};base64,'
                    }
                }
                ]
            }
            ],
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        
        # response = requests.post("https://api.fireworks.ai/inference/v1/chat/completions", headers=headers, json=payload)
        url = "https://api.fireworks.ai/inference/v1/chat/completions"
        response = requests.request("POST", url, headers=headers, data=json.dumps(payload))
        return response.json()['choices'][0]['message']['content']
    
    def get_response_with_gpt4(self, sys_prompt, user_prompt, image_path, max_tokens, temperature):
        if self.model_name not in ['gpt-4o-2024-11-20', 'gpt-4o-mini']:
            print('model_type error! now the value is: ', self.model_name)
            return 
        
        mime_type, PIL_img, base64_image = self.get_image_info(image_path)
        
        headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key_data['OPENAI_API_KEY']}"
            }
            
        payload = {
            "model": self.model_name, 
            "messages": [
            {
            "role": "system",
            "content": [{"type":"text","text": sys_prompt}]
            },
            {
                "role": "user",
                "content": [
                {
                    "type": "text",
                    "text": user_prompt
                },
                {
                    "type": "image_url",
                    "image_url": {
                    "url": f"data:{mime_type};base64,{base64_image}" # f'data:{mime_type};base64,'
                    }
                }
                ]
            }
            ],
            "response_format": {'type': 'json_object'},
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        response = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
        return response.json()['choices'][0]['message']['content']
    
    def get_response_with_qwen(self, sys_prompt, user_prompt, image_path, max_tokens, temperature):
        if self.model_name not in ['qwen2.5-vl-7b-instruct', 'qwen2.5-vl-72b-instruct', 'qwen-vl-max']:
            print('model_type error! now the value is: ', self.model_name)
            return 
        
        mime_type, PIL_img, base64_image = self.get_image_info(image_path)
        
        client = OpenAI(
            api_key=self.api_key_data['QWEN_API_KEY'],
            base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        )
        
        completion = client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                "role": "system",
                "content": [{"type":"text","text": sys_prompt}]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": user_prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            response_format={'type': 'json_object'},
            stream=False,
            max_tokens=max_tokens,
            temperature=temperature
        )
        return completion.choices[0].message.content
    
    def wait_until_ready(self, check_url, timeout=200, interval=2):
        start_time = time.time()
        while True:
            try:
                response = requests.get(check_url)
                if response.status_code == 200:
                    print(f"[OK] {check_url} is healthy.")
                    return True
            except requests.RequestException as e:
                print(f"[WARN] Request failed: {e}")
                return False

            elapsed = time.time() - start_time
            if elapsed > timeout:
                raise TimeoutError(f"[ERROR] {check_url} did not become healthy within {timeout} seconds.")

            time.sleep(interval)
        
    def get_response_with_local_api(self, sys_prompt, user_prompt, image_path):
        if self.model_name not in ['Llama-3.2-11B-Vision-Instruct', 'Qwen2.5-VL-7B-Instruct_local', 'llava']:
            print('model_type error! now the value is: ', self.model_name)
            return 
        
        health_url = "http://127.0.0.1:{}/health".format(self.server_port)
        if self.wait_until_ready(health_url):
            generate_url = "http://127.0.0.1:{}/generate".format(self.server_port)
            response = requests.post(generate_url, data={
                                "sys_prompt": sys_prompt,
                                "user_prompt": user_prompt,
                                "image_path": image_path
                            })
            try:
                return response.json()['response']
            except:
                return response.text
        
    def get_response_with_ft_llama(self, instruction, image_path):
        if self.model_name not in ['ft_llama']:
            print('model_type error! now the value is: ', self.model_name)
            return 
        health_url = "http://127.0.0.1:{}/health".format(self.server_port)
        if self.wait_until_ready(health_url):
            generate_url = "http://127.0.0.1:{}/generate".format(self.server_port)
            response = requests.post(generate_url, data={
                                "instruction": instruction,
                                "image_path": image_path
                                
                            })
            try:
                return response.json()['response']
            except:
                return response.text
        
           
    def get_response(self, sys_prompt, user_prompt, image_path):
        if self.model_name not in ['gpt-4o-2024-11-20', 
                                   'gpt-4o-mini',
                                   'qwen2.5-vl-7b-instruct', 
                                   'qwen2.5-vl-72b-instruct', 
                                   'qwen-vl-max',
                                   'Llama-3.2-11B-Vision-Instruct',
                                   'Qwen2.5-VL-7B-Instruct_local',
                                   'deepseek-v3-fireworks',
                                   'ft_llama',
                                   'llava']:
            print('Please check model_type!!!', self.model_name)
            return 
            
        if self.model_name in ['gpt-4o-2024-11-20', 'gpt-4o-mini']: 
            try:
                return self.get_response_with_gpt4(sys_prompt, user_prompt, image_path, self.max_tokens, self.temperature)
            except:
                return '-1'
        
        elif self.model_name in ['qwen2.5-vl-7b-instruct', 'qwen2.5-vl-72b-instruct', 'qwen-vl-max']:
            return self.get_response_with_qwen(sys_prompt, user_prompt, image_path, self.max_tokens, self.temperature)  
        
        elif self.model_name in ['Llama-3.2-11B-Vision-Instruct', 'Qwen2.5-VL-7B-Instruct_local', 'llava']:
            return self.get_response_with_local_api(sys_prompt, user_prompt, image_path)
        
        elif self.model_name in ['deepseek-v3-fireworks']:
            return self.get_response_with_deepseek_v3_fireworks(sys_prompt, user_prompt, image_path, self.max_tokens, self.temperature)
        
        elif self.model_name in ['ft_llama']:
            return self.get_response_with_ft_llama(sys_prompt, image_path)
        
