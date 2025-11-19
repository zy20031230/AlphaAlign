export CUDA_VISIBLE_DEVICES=2
export VLLM_WORKER_MULTIPROC_METHOD=spawn

MODEL_PATH=(

)

for model_path in ${MODEL_PATH[@]}; do
    python lm_eval/__main__.py --model vllm \
        --model_args pretrained=${model_path},tensor_parallel_size=1,dtype=bfloat16,gpu_memory_utilization=0.85,data_parallel_size=1 \
        --tasks gpqa_main_cot_zeroshot_v1 \
        --batch_size auto \
        --output_path ./outputs/bbh_cot_zeroshot \
        --apply_chat_template \
        --log_samples 

    python lm_eval/__main__.py --model vllm \
        --model_args pretrained=${model_path},tensor_parallel_size=1,dtype=bfloat16,gpu_memory_utilization=0.85,data_parallel_size=1 \
        --tasks mmlu \
        --batch_size auto \
        --output_path ./outputs/mmlu \
        --apply_chat_template \
        --log_samples 

    python lm_eval/__main__.py --model vllm \
        --model_args pretrained=${model_path},tensor_parallel_size=1,dtype=bfloat16,gpu_memory_utilization=0.85,data_parallel_size=1 \
        --tasks gsm8k_v1 \
        --batch_size auto \
        --output_path ./outputs/gsm8k_v1 \
        --apply_chat_template \
        --log_samples 
    

    python lm_eval/__main__.py --model vllm \
        --model_args pretrained=${model_path},tensor_parallel_size=1,dtype=bfloat16,gpu_memory_utilization=0.85,data_parallel_size=1 \
        --tasks bbh_cot_zeroshot_v1 \
        --batch_size auto \
        --output_path ./outputs/bbh_cot_zeroshot \
        --apply_chat_template \
        --log_samples 
done    



