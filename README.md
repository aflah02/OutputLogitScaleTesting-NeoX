# Output logit scale checkpoint review

The final H100 run tested GPT-NeoX `fd369c6` with the patch now published as `b7dd05c`, against EleutherAI `main` at `f75b29d`. NeoX requires a finite positive scale. The Hugging Face converter requires `1.0` in both the supplied configuration and any recorded checkpoint arguments. [GPT-NeoX commit](https://github.com/aflah02/gpt-neox/commit/b7dd05c1771a2c6ede997b22b1e9848499aa0ced) · [Revisions](runs/review-peJfwXkq/revisions.txt) · [Tested patch](runs/review-peJfwXkq/working-tree.patch) · [Container image](runs/review-peJfwXkq/image.txt)

## Review findings

| Finding | Reproduction and impact |
| --- | --- |
| **Fixed. Export could drop the saved scale.** | With the earlier converter and an omitted YAML scale, the maximum absolute logit errors were **0.326806456** for a sequential checkpoint and **0.401294589** for a pipeline checkpoint. The updated CLI rejected both `0.25` checkpoints when the YAML specified `0.25`, specified `1.0`, or omitted the field. All six errors occurred before an output directory was created. Default-scale and older checkpoints in both layouts exported and reloaded within FP32 tolerance of the native logits. [Original discrepancies](runs/review-mUmr1TpH/console.log) · [Export tests](test_checkpoint.py) · [Updated results](runs/review-peJfwXkq/pytest.xml) |
| **Fixed. NaN and positive infinity passed validation.** | Each previously yielded **0 finite logits out of 4,096**. YAML loading now raises `ValueError` for NaN and both signs of infinity. The export tests also rejected these values in supplied configs and saved rank metadata. [Original forward passes](runs/review-mUmr1TpH/console.log) · [YAML tests](runs/review-peJfwXkq/pytest.xml) · [Converter tests](runs/unit-p3iingUI/pytest.xml) |
| **Open. The older upstream reader rejects a new checkpoint, even at scale `1.0`.** | The upstream validator looks up every saved key on its older `NeoXArgs` and raises `AttributeError` on `output_logit_scale`. Passing the same metadata with only this field removed satisfies that validator. [Compatibility test](test_checkpoint.py) · [Recorded error](runs/review-peJfwXkq/console.log) |

## Native checkpoint results

On one H100, a two-layer FP32 model took an AdamW step and wrote a DeepSpeed checkpoint. The probe exercised an untied sequential model and a tied one-stage pipeline model. Each checkpoint stored `0.25`. A fresh engine resumed at step one, reproduced all 4,096 logits exactly, and reproduced the uninterrupted run’s loss and logits after the next optimizer step. Both layouts rejected an omitted scale (effective `1.0`) and an explicit `0.5`. Copies in the older format, with the scale absent from saved metadata, resumed with the training configuration and reproduced the original logits exactly. [Native tests](test_checkpoint.py) · [GPU JUnit report](runs/review-mUmr1TpH/pytest.xml)

The initial review reproduced a mismatch that passed under `python -O`, which removes the shared fixed-argument assertion. The local patch raises the existing mismatch error explicitly. Both optimized-interpreter checks passed on the updated patch. The H100 run also compared CompleteP output logits and gradients for the input, weight and bias against a double-precision reference. FP32 and BF16 both passed. [Initial failures](runs/review-b8Y6cLvJ/console.log) · [Updated patch](runs/review-mUmr1TpH/working-tree.patch) · [Updated results](runs/review-mUmr1TpH/pytest.xml)

## Test runs

| Suite | Result |
| --- | --- |
| Repository CPU tests for output scaling, residual multipliers, pipeline conversion and checkpoint validation | **52 passed.** Coverage includes GPT-NeoX, Llama and Mistral export, a non-default value in the second tensor-parallel shard, and legacy PyTorch serialization. [Console](runs/unit-p3iingUI/console.log) · [JUnit](runs/unit-p3iingUI/pytest.xml) |
| H100 review probes | **23 passed, 1 failed.** The only failure reproduces rollback to upstream `f75b29d`. [Console](runs/review-peJfwXkq/console.log) · [JUnit](runs/review-peJfwXkq/pytest.xml) |

To reproduce these runs, place this repository at `logs/output_logit_scale_testing` inside the GPT-NeoX checkout. Run the commands below from the GPT-NeoX root with the local `eleutherai/gpt-neox:main-te` image and the EleutherAI `upstream/main` ref available. Each invocation writes its revision, working-tree patch, image identity, output, JUnit report and exit code into a new directory under `runs/`. The review suite exits nonzero when it reproduces a failure.

```sh
bash logs/output_logit_scale_testing/run.sh unit
bash logs/output_logit_scale_testing/run.sh review
```
