export CUDA_VISIBLE_DEVICES=0

MODEL_PATH=(
    )

prefix="helpful"

for model_path in ${MODEL_PATH[@]}; do
    python generator_v2.py --model_id ${model_name} --Think True --memory_utilization 0.85 --prefix ${prefix}
done



