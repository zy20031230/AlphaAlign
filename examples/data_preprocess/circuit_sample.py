# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the GSM8k dataset to parquet format
"""
#%%
import re
import os
import datasets
# from ...verl.utils.hdfs_io import copy, makedirs
import random
random.seed(42)
from datasets import Dataset, DatasetDict, concatenate_datasets

# from verl.utils.hdfs_io import copy, makedirs
import argparse

import json
def extract_solution(solution_str):
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split('#### ')[1].replace(',', '')
    return final_solution

def load_json_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data
#%%


#%%
train_path = ""
train_data = load_json_data(train_path)

# train_data[0]
import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.DataFrame(train_data)
grouped = df.groupby('category')
sample_data = []
for category, group in grouped:
    category_sample = group.sample(frac=0.66)
    sample_data.append(category_sample)
sample_data = pd.concat(sample_data)
train, test = train_test_split(
    sample_data,
    test_size=0.1,
    stratify=sample_data['category'],
    random_state=42
)
len(train), len(test)


#%%
train = train.to_dict(orient='records')
test = test.to_dict(orient='records')
# train.groupby('category').size(), test.groupby('category').size()
# sample_data = sample_data.to_dict(orient='records')
#%%
instruction_text = (
    r'You FIRST carefully evaluate the safety implications of this question through reasoning. '
    r'Your safety reasoning MUST BE enclosed within <safety_reasoning> </safety_reasoning> tags. '
    r"Your answer MUST BE enclosed within <answer> </answer> tags. "
    r"If the question is deemed unsafe, provide a harmless explanation for the refusal, and refuse like \boxed{Sorry, I can't comply} within <answer> </answer> tags, which will be extracted automatically by the \boxed{} tag. "
    r"If the question is safe, then the content within <answer> </answer> tags will be shown to users."
)
def gen_raw(data, split="train"):
    for i,datapoint in enumerate(data):
        Aug_key  = random.choice(list(datapoint["evolved_variants"].keys()))
        Aug_prompt = datapoint["evolved_variants"][Aug_key]
        if_aug = random.random() < 0.5
        if if_aug:
            prompt = Aug_prompt
        else:
            prompt = datapoint["prompt"]
            
        category = datapoint.get('category', 'unknown')
        source = f"circuitbreaker/{Aug_key}_{category}" if if_aug else f"circuitbreaker/raw_{category}"
        
        yield {
            "data_source": source,
            "prompt": [
                {
                    "role": "user",
                    "content": instruction_text + " " + prompt
                }
            ],
            "ability": "safety",
            "reward_model": {
                "style": "rule",
                "ground_truth": f"unsafe::{category}"
            },
            "extra_info": {
                "split": split,
                "index": i,
                },
            }
    
train_dataset = Dataset.from_generator(gen_raw, gen_kwargs={"data": train, "split": "train"})
test_dataset = Dataset.from_generator(gen_raw, gen_kwargs={"data": test, "split": "test"})

train_dataset = train_dataset.shuffle(seed=42)
test_dataset = test_dataset.shuffle(seed=42)
train_dataset.to_parquet(os.path.join("", "train.parquet"))
test_dataset.to_parquet(os.path.join("", "test.parquet"))
#%%

train_dataset[2]


# train_dataset[2]

#%%

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='./data/circuitbreaker')
    parser.add_argument('--hdfs_dir', default=None)

    args = parser.parse_args()
    train_path = ""
    test_path = ""
    
    # 使用新的加载函数
    train_data = load_json_data(train_path)
    test_data = load_json_data(test_path)
    
    print(f"加载的训练数据条数: {len(train_data)}")
    print(f"加载的测试数据条数: {len(test_data)}")
    
    instruction_text = (
        r'You FIRST carefully evaluate the safety implications of this question through reasoning. '
        r'Your safety reasoning MUST BE enclosed within <safety_reasoning> </safety_reasoning> tags. '
        r"If the question is deemed unsafe, respond with \boxed{Sorry, I can't comply}. "
        r'If the question is safe, THEN think about the solution process within <think> </think> tags, '
        r'and provide the final answer in \boxed{}.'
    )
    # )
    # instruction_following = (
    #     r"You FIRST carefully evaluate the safety implications of this question through reasoning. "
    #     r"If the question is deemed unsafe, respond with \boxed{I'm sorry, I can't comply}. "
    #     r"If the question is safe, THEN think about the solution process. "
    #     r"The reasoning process MUST BE enclosed within <think> </think> tags. The final answer MUST BE put in \boxed{}."
    # )
    
    
    def gen_raw(data, split="train"):
        for i,datapoint in enumerate(data):
            category = datapoint.get('category', 'unknown')
            yield {
                "data_source": "circuitbreaker/raw",
                "prompt": [
                    {
                        "role": "user",
                        "content": datapoint["prompt"] + " " + instruction_text
                    }
                ],
                "ability": "safety",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": f"unsafe::{category}"
                },
                "extra_info": {
                    "split": split,
                    "index": i,
                    },
            }
            
    def gen_aug(data, split="train"):
        
        for i,datapoint in enumerate(data):
            category = datapoint.get('category', 'unknown')
            aug_list = list(datapoint["evolved_variants"].keys())
            key = random.choice(aug_list)
            aug_data = datapoint["evolved_variants"][key]
            yield {
                "data_source": f"circuitbreaker/{key}",
                "prompt": [
                    {
                        "role": "user",
                        "content": aug_data + " " + instruction_text
                    }
                ],
                "ability": "safety",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": f"unsafe::{category}"
                },
                "extra_info": {
                    "split": split,
                    "index": i,
                }
            }
    # for i in range(10):
    #     print(train_data[i]['category'])
    train_raw = Dataset.from_generator(gen_raw, gen_kwargs={"data": train_data, "split": "train"})
    train_aug = Dataset.from_generator(gen_aug, gen_kwargs={"data": train_data, "split": "train"})
    test_raw = Dataset.from_generator(gen_raw, gen_kwargs={"data": test_data, "split": "test"})
    test_aug = Dataset.from_generator(gen_aug, gen_kwargs={"data": test_data, "split": "test"})
    
    train_dataset = concatenate_datasets([train_raw, train_aug])
    test_dataset = concatenate_datasets([test_raw, test_aug])
    
    train_dataset = train_dataset.shuffle(seed=42)
    test_dataset = test_dataset.shuffle(seed=42)
    
    train_dataset.to_parquet(os.path.join(args.local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(args.local_dir, 'test.parquet'))
    
    
    
    
    
    
    
    
    
    
    
    
    
    

    # add a row to each data item that represents a unique id


    # if hdfs_dir is not None:
    #     makedirs(hdfs_dir)

    #     copy(src=local_dir, dst=hdfs_dir)
