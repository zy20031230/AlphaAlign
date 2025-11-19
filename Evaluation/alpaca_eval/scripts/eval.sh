export OPENAI_API_KEY=
model_name="alignment"
PATH=""
reference_outputs=""
alpaca_eval --model_outputs $PATH/${model_name}.json \
--annotators_config alpaca_eval_gpt4_turbo_fn \
--output_path $PATH/${model_name}.json \
--reference_outputs $reference_outputs