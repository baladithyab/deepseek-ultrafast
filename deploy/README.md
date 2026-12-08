# Deployment

## Build the image

```sh
docker build -f deploy/Dockerfile --build-arg DSUF_SM=sm_103a -t deepseek-ultrafast .   # GB300, B300
docker build -f deploy/Dockerfile -t deepseek-ultrafast .                                  # B200
```

## Build a vLLM base for managed BIS

For a single four-B200 worker, build the engine-only image from the fork root:

```sh
docker buildx build --platform linux/amd64 -f deploy/bis-vllm.Dockerfile \
    -t ultrafast-bis-vllm:b200 --load .
```

This recipe contains pinned vLLM, the UltraFast CUDA wheel, and the shim. It does not include model weights, registry credentials, or the BIS worker. Use a native amd64 builder for the CUDA compile. To use the image in an internal BIS smoke, publish it to an approved private registry and set `bis_llm.config.custom_engine.image` to the resulting digest, `framework: vllm`, and `baseten_patches: false`.

Set the worker environment `ULTRAFAST_NATIVE_ENGINE=1` and `ULTRAFAST_KV_EVENTS=1`. Pass `--max-num-seqs=1` and a matching explicit `--block-size=32` via `extra_engine_args`. The managed harness turns vLLM prefix caching on regardless of `--no-enable-prefix-caching` and rejects `engine_config` for custom engines, so the shim turns it off at startup and logs a warning. Turn off Dynamo event routing for the first smoke: the test is whether the worker generates, reuses its local cache, and sends accepted KV events. See [the adapter's test instructions](../adapters/vllm/README.md#one-worker-kv-events).

## Run with Docker

```sh
docker run -d --network host redis:7 redis-server --bind 127.0.0.1 --save '' --appendonly no
docker run -d --gpus all --network host --device /dev/infiniband --ulimit memlock=-1 \
    -v "$PWD/models:/models:ro" deepseek-ultrafast
```

The image serves on GPUs 0-3 by default. On an 8-GPU B300 machine, serve TP8 on all eight:

```sh
docker run -d --gpus all --network host --device /dev/infiniband --ulimit memlock=-1 \
    -v "$PWD/models:/models:ro" deepseek-ultrafast --gpus 0,1,2,3,4,5,6,7 --port 8000
```

## Run on Kubernetes

Set the image and the `deepseek-ultrafast-models` volume in `kubernetes.yaml`, then:

```sh
kubectl apply -f deploy/kubernetes.yaml
```

For TP8 on 8-GPU B300 nodes, set the container's `--gpus 0,1,2,3,4,5,6,7` and `nvidia.com/gpu: 8`.

## Configuration

- `DSUF_REDIS_URL` (default `redis://127.0.0.1:6379`): the Redis shared by replicas
- `DSUF_KV_HOST`, `DSUF_KV_PORT` (default port `19500`): the address peers reach for KV transfer
- `serve` flags: `--gpus`, `--port`, `--max-seq`, `--chunk`, `--model-name`, `--ckpt`
