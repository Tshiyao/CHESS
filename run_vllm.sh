# export CUDA_VISIBLE_DEVICES=0,1
export CUDA_VISIBLE_DEVICES=0

python3 -m vllm.entrypoints.openai.api_server \
--model /root/public_data/model/Qwen/Qwen3-8B \
--logprobs-mode processed_logprobs \
--host 0.0.0.0 --port 10303 \
--gpu-memory-utilization 0.60 \
--served-model-name Qwen3-8B \
--dtype bfloat16 \
--tensor-parallel-size 1 \
--max-model-len 32768 \
--trust-remote-code


# curl http://127.0.0.1:10304/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "Qwen3-32B"messages": [{"role": "user", "content": "请介绍下西安，要求500字以内"}]}'


# curl https://c-2057358510999797762.dzai.scnet.cn:58043/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "Qwen3-32B","messages": [{"role": "user", "content": "请介绍下西安，要求500字以内"}]}'

