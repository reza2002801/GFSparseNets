#!/usr/bin/bash
# Wait until nvidia-smi AND the framework's CUDA init succeed. nvidia-smi alone is
# insufficient: on some clusters jobs still fail with CUDA_ERROR_SYSTEM_NOT_READY
# for a while after the allocation starts.

_stagger_array_task() {
  if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    local stagger=$(( SLURM_ARRAY_TASK_ID % 30 + 1 ))
    echo "Stagger sleep ${stagger}s (task ${SLURM_ARRAY_TASK_ID})"
    sleep "${stagger}"
  fi
}

# _wait_for_cuda <max_wait> <python> <label> <probe-snippet>
_wait_for_cuda() {
  local max_wait="$1" py="$2" label="$3" probe="$4"
  local waited=0

  _stagger_array_task

  while ! nvidia-smi >/dev/null 2>&1; do
    if (( waited >= max_wait )); then
      echo "ERROR: nvidia-smi not ready after ${max_wait}s on $(hostname)" >&2
      return 1
    fi
    echo "Waiting for nvidia-smi... ${waited}s"
    sleep 10
    waited=$((waited + 10))
  done

  sleep 5

  while ! "${py}" -c "${probe}" >/dev/null 2>&1; do
    if (( waited >= max_wait )); then
      echo "ERROR: ${label} CUDA not ready after ${max_wait}s on $(hostname)" >&2
      nvidia-smi -L || true
      return 1
    fi
    echo "Waiting for ${label} CUDA... ${waited}s"
    sleep 15
    waited=$((waited + 15))
  done

  sleep 3
  nvidia-smi -L || true
}

# JAX (HyperGrid) — usage: wait_for_gpu [max_wait] [python]
wait_for_gpu() {
  _wait_for_cuda "${1:-600}" "${2:-python}" "JAX" \
    'import jax; assert jax.devices("gpu"); print("jax devices:", jax.devices())'
}

# PyTorch (Bag) — usage: wait_for_torch_gpu [max_wait] [python]
wait_for_torch_gpu() {
  _wait_for_cuda "${1:-600}" "${2:-python}" "torch" \
    'import torch; assert torch.cuda.is_available(); print("torch cuda:", torch.cuda.get_device_name(0))'
}
