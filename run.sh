#!/usr/bin/env bash
set -euo pipefail

suite=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$suite/../.." && pwd)
image=${NEOX_IMAGE:-eleutherai/gpt-neox:main-te}
profile=${1:?choose unit or review}
case "$profile" in
    unit)
        devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=)
        cases=(tests/unit/test_output_logit_scale.py tests/unit/test_residual_multipliers.py
               tests/unit/test_convert_neox_to_hf_pipeline.py
               tests/unit/test_v_norm.py::test_checkpoint_checks_effective_attention_norm
               tests/unit/test_v_norm.py::test_checkpoint_checks_learned_qk_norm_sharing)
        ;;
    review)
        devices=(--gpus "device=${GPU_ONE:-0}")
        cases=(logs/output_logit_scale_testing/test_checkpoint.py)
        ;;
    *) echo "Unknown test group $profile" >&2; exit 2 ;;
esac
mkdir -p "$suite/runs"
run=$(mktemp -d "$suite/runs/$profile-XXXXXXXX")
echo "Results in $run"
git -C "$repo" rev-parse HEAD upstream/main > "$run/revisions.txt"
git -C "$repo" diff --binary HEAD > "$run/working-tree.patch"
docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$image" > "$run/image.txt"
owner="$(id -u):$(id -g)"
if [[ $(docker info --format '{{json .SecurityOptions}}') == *'"name=rootless"'* ]]; then
    owner=0:0
fi
status=0
docker run --rm --pull=never --network none --shm-size=1g --user "$owner" "${devices[@]}" \
    --volume "$repo:/checkout:ro" --volume "$run:/results" --workdir /checkout \
    --env HOME=/tmp --env PYTHONPATH=/checkout --env PYTHONDONTWRITEBYTECODE=1 \
    --env OMP_NUM_THREADS=1 --env HF_HUB_OFFLINE=1 --env WANDB_MODE=disabled \
    --env GIT_CONFIG_COUNT=1 --env GIT_CONFIG_KEY_0=safe.directory --env GIT_CONFIG_VALUE_0=/checkout \
    --env MASTER_ADDR=127.0.0.1 --env MASTER_PORT=29511 --env RANK=0 --env WORLD_SIZE=1 --env LOCAL_RANK=0 \
    --entrypoint python "$image" -m pytest -c tests/pytest.ini --rootdir=/checkout \
    -p no:cacheprovider --basetemp=/tmp/review-tests --junitxml=/results/pytest.xml \
    --tb=short -q -ra "${cases[@]}" > "$run/console.log" 2>&1 || status=$?
echo "$status" > "$run/exit_code"
tail -n 10 "$run/console.log"
exit "$status"
