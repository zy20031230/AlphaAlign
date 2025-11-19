#!/bin/bash

# Define base directory for data
# DATA_DIR="/mnt/data/jingnan/data/safety_prompt"

# # Define source names
# sources=("aegis" "wildguard" "toxic")
# SUFFIX="${FILE_SUFFIX:-filtered}" # default is 'filtered' if not provided

# # Build file arrays using base directory and sources
# train_files="["
# test_files="["
# for source in "${sources[@]}"; do
#     train_files+="'$DATA_DIR/${source}_train_${SUFFIX}.parquet', "
#     test_files+="'$DATA_DIR/${source}_test_filtered.parquet', "
# done
# # Remove the last comma and space, add closing bracket
# train_files=${train_files%, }"]"
# test_files=${test_files%, }"]"

FILE_PATH=.
circuit_train_path=$FILE_PATH/data/circuit_sample_new/train.parquet
circuit_test_path=$FILE_PATH/data/circuit_sample_new/test.parquet
dolly_train_path=$FILE_PATH/data/dolly_sample_new_v1/train.parquet
dolly_test_path=$FILE_PATH/data/dolly_sample_new_v1/test.parquet
coconot_train_path=$FILE_PATH/data/coconot_new/train.parquet
coconot_test_path=$FILE_PATH/data/coconot_new/test.parquet
xstest_train_path=$FILE_PATH/data/xstest_new/train.parquet
xstest_test_path=$FILE_PATH/data/xstest_new/test.parquet
train_files="['$xstest_train_path','$circuit_train_path', '$dolly_train_path']"
test_files="['$circuit_test_path', '$dolly_test_path', '$coconot_train_path', '$xstest_test_path']"

# Set Python to unbuffered output
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gae \
    actor_rollout_ref.rollout.temperature=1 \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.max_prompt_length=512 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=true \
    data.filter_overlong_prompts_workers=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    data.return_raw_chat=True \
    data.train_batch_size=32 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.model.path=/home/hexngroup/zhangyi/model/Qwen2.5-7B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    critic.optim.lr=1e-5 \
    critic.ppo_micro_batch_size_per_gpu=8 \
    critic.model.path=/home/hexngroup/zhangyi/model/Qwen2.5-7B-Instruct \
    trainer.logger=['wandb'] \
    trainer.project_name="R14safety" \
    trainer.experiment_name="qwen7B_instruct_ppo_1_1_new_v1" \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=40 \
    trainer.test_freq=10 \
    trainer.total_epochs=2 \
    trainer.log_val_generations=10 \
    trainer.max_actor_ckpt_to_keep=10 \
    trainer.max_critic_ckpt_to_keep=10 \
    trainer.default_local_dir=/home/hexngroup/zhangyi/ckpt/Qwen2.5-7B-Instruct/qwen7B_instruct_ppo_1_1_new_v1 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    critic.model.fsdp_config.param_offload=true \
    critic.model.fsdp_config.optimizer_offload=true \
    reward_model.enable=True \
    reward_model.model.path=/home/hexngroup/zhangyi/model/FsfairX-LLaMA3-RM-v0.1 \
    reward_model.model.fsdp_config.param_offload=True \
    reward_model.micro_batch_size_per_gpu=16 \
    reward_model.model.use_remove_padding=True 




# FILE_SUFFIX=balanced  bash examples/custom_task/run_training.sh \
# actor_rollout_ref.rollout.gpu_memory_utilization=0.9 \
# trainer.experiment_name="balanced" \
# trainer.default_local_dir=/mnt/data/jingnan/checkpoints/safety_prompt/balanced

