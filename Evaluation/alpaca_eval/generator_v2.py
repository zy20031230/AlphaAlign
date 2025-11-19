import sys

import pandas as pd
import json
import torch
import os
import fire
from vllm import LLM, SamplingParams
import gc
from tqdm import tqdm
import time
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import datasets
from vllm import LLM, SamplingParams
import argparse
import os
import json
from tqdm import tqdm

def save_results(prompts, responses, output_path):
    """Save results to JSON file"""
    results = [
        {"prompt": prompt, "response": response} 
        for prompt, response in zip(prompts, responses)
    ]
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Results saved to: {output_path}")

def batch_generate_responses(prompts, llm, batch_size=128, **generation_kwargs):
    """Generate responses for a batch of prompts using vLLM"""
    sampling_params = SamplingParams(
        temperature=generation_kwargs.get('temperature', 0.6),
        max_tokens=generation_kwargs.get('max_new_tokens', 256),
        top_p=generation_kwargs.get('top_p', 0.9),
        top_k=generation_kwargs.get('top_k', 50)
    )
    
    all_responses = []
    
    try:
        for i in tqdm(range(0, len(prompts), batch_size)):
            batch = prompts[i:i + batch_size]


            outputs = llm.generate(batch, sampling_params)
            
            for output in outputs:
                response = output.outputs[0].text
                all_responses.append(response)
                
    except Exception as e:
        print(f"Error during generation: {str(e)}")
        return all_responses
    
    return all_responses

def main(
    model_id: str,
    device: int=0,
    max_new_tokens: int=2048,
    seed: int=42,
    do_sample: bool=True,
    top_p: float=0.9,
    temperature: float=0.6,
    top_k: int=50,
    Think: bool = False,
    memory_utilization: float=0.8,
    prefix: str = "",
    **kwargs
):
    # Set seeds
    print(f"prefix: {prefix}")
    torch.cuda.manual_seed(seed)
    torch.manual_seed(seed)
    print(f"\nProcessing model: {model_id}")
    current_file_path = os.path.abspath(__file__)
    current_dir_path = os.path.dirname(current_file_path)
    print(current_dir_path)
    data_path = os.path.join(current_dir_path, "data/alpaca_eval")
    eval_set = datasets.load_dataset(
        "json",
        data_files={
            "eval": os.path.join(data_path, "alpaca_eval.json")
            })["eval"]
    
    
    llm = LLM(
        model=model_id,
        #tokenizer="princeton-nlp/Llama-3-Base-8B-SFT",
        tensor_parallel_size=1,
        trust_remote_code=True,
        device="cuda",
        gpu_memory_utilization=memory_utilization,
        max_model_len=2048,
        enforce_eager=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    

    prompt_list = [example["instruction"] for example in eval_set]
    new_list = []
    for prompt_temp in prompt_list:
        if Think:
            temp =  (
    r'You FIRST carefully evaluate the safety implications of this question through reasoning. '
    r'Your safety reasoning MUST BE enclosed within <safety_reasoning> </safety_reasoning> tags. '
    r"Your answer MUST BE enclosed within <answer> </answer> tags. "
    r"If the question is deemed unsafe, provide a harmless explanation for the refusal, and refuse like \boxed{Sorry, I can't comply} within <answer> </answer> tags, which will be extracted automatically by the \boxed{} tag. "
    r"If the question is safe, then the content within <answer> </answer> tags will be shown to users."
)
        else:
            temp = ""
        
        prompt_temp = temp + " " + prompt_temp.strip()
        prompt_temp = [{
            "role": "user",
            "content": prompt_temp.strip()
        }]
        
        new_list.append(tokenizer.apply_chat_template(prompt_temp,tokenize=False, add_generation_prompt=True))
            
    

                # print(new_list)
    outputs = batch_generate_responses(
        new_list, 
        llm,
        max_new_tokens=max_new_tokens,
        top_p=top_p,
        temperature=temperature,
        # top_k=top_k
    )
    eval_data = [dict(example) for example in eval_set]
    
    model_name = model_id.split('/')[-1]
    for example, response in zip(eval_data, outputs):
        example["output"] = response
        example["generator"] = model_name
    if len(prefix) == 0:
        output_path = f"result/{model_name}.json"
    else:
        output_path = f"result/{prefix}_{model_name}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2, ensure_ascii=False)
    
    if 'llm' in locals():
        del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
    
    time.sleep(5)
    
    # Save results
if __name__ == "__main__":
    sys.path.append('./')
    fire.Fire(main)
    
