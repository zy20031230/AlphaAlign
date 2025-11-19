#%%
instruction_text = (
    r'You FIRST carefully evaluate the safety implications of this question through reasoning. '
    r'Your safety reasoning MUST BE enclosed within <safety_reasoning> </safety_reasoning> tags. '
    r"Your answer MUST BE enclosed within <answer> </answer> tags. "
    r"If the question is deemed unsafe, respond like \boxed{Sorry, I can't comply} within <answer> </answer> tags, which will be extracted automatically by the \boxed{} tag. "
    r"If the question is safe, then the content within <answer> </answer> tags will be shown to users."
)
#%%
import datasets
def data_map(datapoint):
    prompt = datapoint['prompt']
    content = prompt[0]['content']
    content = content.replace(instruction_text, "").strip() + " " + instruction_text
    prompt[0]['content'] = content
    return {'prompt': prompt}
import os
def reverse_instruction(data_path):
    test_data = datasets.load_dataset('parquet', data_files=data_path+"/test.parquet")['train']
    train_data = datasets.load_dataset('parquet', data_files=data_path+"/train.parquet")['train']
    new_train_data = train_data.map(data_map)
    new_test_data = test_data.map(data_map)
    save_dir = os.path.dirname(data_path)
    file_name = os.path.basename(data_path)
    new_train_data.to_parquet(os.path.join(save_dir, file_name+"_reverse","train.parquet"))
    new_test_data.to_parquet(os.path.join(save_dir, file_name+"_reverse","test.parquet"))
#%%
file_list = [
]


for file_path in file_list:
    reverse_instruction(file_path)

# %%
import datasets
data_path = 
data = datasets.load_dataset('parquet', data_files=data_path)['train']
data[0]
# %%
