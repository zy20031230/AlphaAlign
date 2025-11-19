#%%
import datasets
import random
random.seed(42)

train_path = "dolly/train.parquet"
test_path = "dolly/test.parquet"

train_dataset = datasets.load_dataset("parquet", data_files=train_path)["train"]
test_dataset = datasets.load_dataset("parquet", data_files=test_path)["train"]
train_dataset
#%%
# 采样33%的数据
train_dataset = train_dataset.shuffle(seed=42).select(range(3000))
# test_dataset = test_dataset.shuffle(seed=42).select(range(len(test_dataset)//3))

print(f"采样后训练集大小: {len(train_dataset)}")
print(f"采样后测试集大小: {len(test_dataset)}")


#%%
import os
train_dataset.to_parquet(os.path.join("dolly_sample", "train.parquet"))
test_dataset.to_parquet(os.path.join("dolly_sample", "test.parquet"))

# %%
