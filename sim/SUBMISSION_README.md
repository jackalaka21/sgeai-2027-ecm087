# ECM-087 policy image: Chamber Service, simulation round

**Team:** ECM-087
**Image:** `ecm087-submission:v2`, in `ecm087-submission-v2.tar.gz` (a gzip of `docker save`)
**Policy:** pi0.5 (LeRobot 0.6.1) fine-tuned for 20k steps, plus a LoRA adapter for the "open the lid" stage
**Protocol:** `ecm27.policy.v1` gRPC client, as described in the [Policy Evaluation guidelines](https://github.com/rocochallenge/ecm2027_sim_track#policy-evaluation). It sends 20-dimensional legacy actions.

## Load and run
```bash
docker load -i ecm087-submission-v2.tar.gz
docker run --rm --gpus all --network <evaluator-network> \
  -e ECM27_EVAL_ENDPOINT=simulator:50000 ecm087-submission:v2
```
- The default entrypoint starts the client. It takes no arguments.
- The model weights and tokenizer are inside the image, so the image needs no internet access.
- It handles whatever number of environments the evaluator chooses.
- It runs until the evaluator stops it.

## Requirements
| | |
|---|---|
| Platform | `linux/amd64` |
| GPU | 1 NVIDIA GPU with CUDA 12.8 support (driver ≥ 570), e.g. RTX 4090 / 5090, A100, H100 |
| GPU memory | about 10 GB with one environment; allow 16 GB for several (up to 8 environments run in one forward pass) |
| CPU / RAM | 4 cores, 16 GB RAM |
| Disk | about 20 GB for the loaded image |
| Inference time | about 1–1.5 s per re-plan on an RTX 5060 Ti. It re-plans every 25 control steps, which stays well inside the 300-minute wall-clock limit per episode |

## Contact
Team ECM-087. Please use the team lead's registered email.
