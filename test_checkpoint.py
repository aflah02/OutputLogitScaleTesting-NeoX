"""Exercise output scaling with on-disk DeepSpeed checkpoints and the HF exporter."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import deepspeed
import pytest
import torch
import torch.distributed as dist
import yaml
from deepspeed.runtime.activation_checkpointing import checkpointing
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
from transformers import GPTNeoXForCausalLM

from megatron import mpu
from megatron.checkpointing import load_checkpoint, save_checkpoint
from megatron.model import GPT2ModelPipe
from megatron.model.transformer import ParallelLinear
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_neox_to_hf


SCALE = 0.25
CONFIG = dict(
    global_num_gpus=1,
    train_micro_batch_size_per_gpu=1,
    model_parallel_size=1,
    pipe_parallel_size=0,
    use_cpu_initialization=True,
    precision="fp32",
    tokenizer_type="CharLevelTokenizer",
    num_layers=2,
    hidden_size=32,
    num_attention_heads=4,
    seq_length=8,
    max_position_embeddings=8,
    pos_emb="rotary",
    rotary_pct=1.0,
    norm="layernorm",
    gpt_j_residual=False,
    hidden_dropout=0.0,
    attention_dropout=0.0,
    init_method="normal",
    output_layer_init_method="normal",
    no_save_rng=True,
    no_load_rng=True,
)


@pytest.fixture(scope="module")
def topology():
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    topo = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topo)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(37)
    try:
        yield topo
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


def build(config, topology):
    args = NeoXArgs(**config)
    args.build_tokenizer()
    torch.manual_seed(37)
    module = GPT2ModelPipe(args, topology=topology)
    if not args.pipe_parallel_size:
        module = module.to_sequential()
    module.cuda()
    engine = deepspeed.initialize(
        model=module,
        optimizer=torch.optim.AdamW(module.parameters(), lr=0.001),
        dist_init_required=False,
        config={"train_batch_size": 1, "steps_per_print": 1000},
    )[0]
    return args, engine


def batch():
    ids = torch.tensor([[11, 45, 38, 97, 55, 8, 24, 12, 19]], device="cuda")
    positions = torch.arange(8, device="cuda")[None]
    mask = torch.ones(1, 1, 8, 8, dtype=torch.bool, device="cuda").triu(1)
    return (ids[:, :-1], positions, mask), (
        ids[:, 1:],
        torch.ones_like(positions).float(),
    )


@torch.no_grad()
def logits(engine):
    engine.eval()
    return engine.module(batch()[0]).detach().clone()


def train_step(engine, pipeline):
    engine.train()
    inputs, targets = batch()
    if pipeline:
        loss = engine.train_batch(data_iter=iter([(inputs, targets)]))
    else:
        scores = engine(inputs)
        loss = torch.nn.functional.cross_entropy(
            scores.flatten(0, 1), targets[0].flatten()
        )
        engine.backward(loss)
        engine.step()
    assert torch.isfinite(loss)
    return loss.item()


@pytest.fixture(
    scope="module", params=[0, 1], ids=["sequential-untied", "pipeline-tied"]
)
def trained(request, topology, tmp_path_factory):
    pipe = request.param
    root = tmp_path_factory.mktemp("native")
    config = dict(CONFIG, pipe_parallel_size=pipe, no_weight_tying=not pipe)
    args, engine = build(dict(config, output_logit_scale=SCALE), topology)
    before = logits(engine)
    train_step(engine, pipe)
    first = logits(engine)
    assert not torch.equal(before, first)
    assert engine.global_steps == 1
    args.save = str(root)
    save_checkpoint(args, 1, engine, None, None)
    tag = root / "global_step1"
    rank_file = tag / "mp_rank_00_model_states.pt"
    assert (
        torch.load(rank_file, map_location="cpu", weights_only=False)["args"][
            "output_logit_scale"
        ]
        == SCALE
    )
    assert bool(list(tag.glob("layer_*-model_*-model_states.pt"))) == bool(pipe)
    next_loss = train_step(engine, pipe)
    assert engine.global_steps == 2
    return SimpleNamespace(
        root=root,
        config=config,
        first=first,
        second=logits(engine),
        next_loss=next_loss,
        pipe=pipe,
        rank_file=rank_file,
    )


def resume(config, topology, source):
    args, engine = build(config, topology)
    args.load = str(source)
    assert load_checkpoint(args, engine, None, None, iteration=1) == 1
    return engine


def test_matching_optimizer_resume(trained, topology):
    engine = resume(
        dict(trained.config, output_logit_scale=SCALE), topology, trained.root
    )
    torch.testing.assert_close(logits(engine), trained.first, rtol=0, atol=0)
    assert train_step(engine, trained.pipe) == trained.next_loss
    assert engine.global_steps == 2
    torch.testing.assert_close(logits(engine), trained.second, rtol=0, atol=0)


@pytest.mark.parametrize(
    "overrides", [{}, {"output_logit_scale": 0.5}], ids=["omitted", "different"]
)
def test_mismatch_is_rejected(trained, topology, overrides):
    with pytest.raises((ValueError, AssertionError), match="output_logit_scale"):
        resume(trained.config | overrides, topology, trained.root)


def test_legacy_checkpoint(trained, topology, tmp_path):
    root = tmp_path / "legacy"
    shutil.copytree(trained.root, root)
    rank_file = root / trained.rank_file.relative_to(trained.root)
    state = torch.load(rank_file, map_location="cpu", weights_only=False)
    del state["args"]["output_logit_scale"]
    torch.save(state, rank_file)
    engine = resume(dict(trained.config, output_logit_scale=SCALE), topology, root)
    torch.testing.assert_close(logits(engine), trained.first, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_completep_bias_and_gradients(topology, dtype):
    scale = 0.8333333333333334
    args = NeoXArgs(
        **CONFIG,
        parameterization="completep",
        mup_base_hidden_size=16,
        mup_base_num_layers=1,
        mup_output_temp=2.0,
        output_logit_scale=scale,
        no_weight_tying=True,
        use_bias_in_output_layer=True,
    )
    args.build_tokenizer()
    torch.manual_seed(71)
    layer = ParallelLinear(args).cuda().to(dtype)
    weight, bias = layer.final_linear.weight, layer.final_linear.bias
    with torch.no_grad():
        bias.uniform_(-0.3, 0.3)
    x = torch.randn(
        1, 8, args.hidden_size, device="cuda", dtype=dtype, requires_grad=True
    )
    scores, _ = layer(x)
    incoming = torch.randn_like(scores)
    grads = torch.autograd.grad(scores, (x, weight, bias), incoming)
    ref_x, ref_w, ref_b = [
        t.detach().double().requires_grad_() for t in (x, weight, bias)
    ]
    expected = scale * ((ref_x / 4) @ ref_w.T + ref_b)
    expected_grads = torch.autograd.grad(
        expected, (ref_x, ref_w, ref_b), incoming.double()
    )
    for actual, reference in zip((scores, *grads), (expected, *expected_grads)):
        relative_error = (actual.double() - reference).norm() / reference.norm()
        assert relative_error.item() < (0.01 if dtype == torch.bfloat16 else 1e-5)


@pytest.mark.parametrize(
    "yaml_scale",
    [SCALE, None, 1.0],
    ids=["matching-yaml", "omitted-yaml", "default-yaml"],
)
def test_export_rejects_scaled_checkpoint(trained, tmp_path, yaml_scale):
    config = trained.config.copy()
    if yaml_scale is not None:
        config["output_logit_scale"] = yaml_scale
    yaml_file = tmp_path / "model.yml"
    yaml_file.write_text(yaml.safe_dump(config))
    destination = tmp_path / "hf"
    with pytest.raises(NotImplementedError, match="output_logit_scale=0.25"):
        convert_neox_to_hf.main(
            [
                "--input_dir",
                str(trained.rank_file.parent),
                "--output_dir",
                str(destination),
                "--config_file",
                str(yaml_file),
                "--architecture",
                "neox",
                "--precision",
                "fp32",
                "--no_save_tokenizer",
            ]
        )
    assert not destination.exists()


@pytest.mark.parametrize("pipe", [0, 1], ids=["sequential-untied", "pipeline-tied"])
@torch.no_grad()
def test_default_and_legacy_exports_match_native_logits(topology, tmp_path, pipe):
    config = dict(CONFIG, pipe_parallel_size=pipe, no_weight_tying=not pipe)
    args, engine = build(config, topology)
    expected = logits(engine)
    args.save = str(tmp_path)
    save_checkpoint(args, 0, engine, None, None)
    checkpoint = tmp_path / "global_step0"
    rank_file = checkpoint / "mp_rank_00_model_states.pt"
    state = torch.load(rank_file, map_location="cpu", weights_only=False)
    assert state["args"]["output_logit_scale"] == 1.0
    for legacy in (False, True):
        if legacy:
            del state["args"]["output_logit_scale"]
            torch.save(state, rank_file)
        destination = tmp_path / ("legacy-hf" if legacy else "default-hf")
        model = convert_neox_to_hf.convert(
            checkpoint, config, destination, sequential=not pipe, precision="fp32"
        )
        model.save_pretrained(destination)
        reloaded = GPTNeoXForCausalLM.from_pretrained(destination).cuda().eval()
        torch.testing.assert_close(
            reloaded(batch()[0][0]).logits, expected, rtol=2e-5, atol=2e-6
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_scale_is_rejected_at_yaml_load(tmp_path, value):
    config_file = tmp_path / "model.yml"
    config_file.write_text(yaml.safe_dump(dict(CONFIG, output_logit_scale=value)))
    with pytest.raises(ValueError, match="output_logit_scale must be finite"):
        NeoXArgs.from_ymls([str(config_file)])


def test_optimized_python_checks_saved_scale(trained):
    script = """
import sys, torch
from types import SimpleNamespace
from megatron.checkpointing import check_checkpoint_args
saved = torch.load(sys.argv[1], map_location='cpu', weights_only=False)['args']
current = SimpleNamespace(**(saved | {'output_logit_scale': 1.0}))
try:
    check_checkpoint_args(current, saved)
except (ValueError, AssertionError) as error:
    if 'output_logit_scale' not in str(error):
        raise
else:
    sys.exit('Optimized Python accepted a different output_logit_scale')
"""
    result = subprocess.run(
        [sys.executable, "-O", "-c", script, str(trained.rank_file)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_upstream_reader_accepts_default_scale(topology, tmp_path):
    args, engine = build(CONFIG, topology)
    args.save = str(tmp_path / "default")
    save_checkpoint(args, 0, engine, None, None)
    rank_file = Path(args.save, "global_step0", "mp_rank_00_model_states.pt")
    base = Path("/results/revisions.txt").read_text().splitlines()[1]
    archive = tmp_path / "upstream.tar"
    checkout = tmp_path / "upstream"
    checkout.mkdir()
    subprocess.run(["git", "archive", "--output", str(archive), base], check=True)
    subprocess.run(["tar", "-xf", str(archive), "-C", str(checkout)], check=True)
    script = """
import sys, torch, yaml
from megatron.neox_arguments import NeoXArgs
from megatron.checkpointing import check_checkpoint_args
args = NeoXArgs(**yaml.safe_load(sys.argv[2]))
args.build_tokenizer()
saved = torch.load(sys.argv[1], map_location='cpu', weights_only=False)['args']
check_checkpoint_args(args, {k: v for k, v in saved.items() if k != 'output_logit_scale'})
check_checkpoint_args(args, saved)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(rank_file), yaml.safe_dump(CONFIG)],
        cwd=checkout,
        env=os.environ | {"PYTHONPATH": str(checkout), "GIT_DIR": "/checkout/.git"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
