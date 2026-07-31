# export CUDA_VISIBLE_DEVICES=0,1
export CUDA_VISIBLE_DEVICES=0

python3 -m vllm.entrypoints.openai.api_server \
--model /root/bge_m3 \
--logprobs-mode processed_logprobs \
--host 0.0.0.0 --port 10304 \
--gpu-memory-utilization 0.35 \
--served-model-name bge-m3 \
--dtype bfloat16 \
--tensor-parallel-size 1 \
--max-model-len 8192 \
--task embedding \
--trust-remote-code

