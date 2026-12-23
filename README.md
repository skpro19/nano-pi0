# nano-pi0

## Training diagnostics

With the LIBERO demonstrations, pretrained VLM and CUDA available, run from the project root:

```sh
uv sync --locked
uv run --locked scripts/train.py
```

Start TensorBoard in another terminal:

```sh
uv run --locked tensorboard --logdir outputs/tensorboard
```

Open <http://localhost:6006> and select **Custom Scalars**. The aggregate loss chart
and 13 breakdown charts compare training and validation by completed epoch.
The regular Scalars tab also shows each split separately.

In `configs/train.yaml`, each breakdown can be enabled independently:

```yaml
diagnostics:
  loss_by_tau: true
  loss_by_action_component: true
  loss_by_horizon: true
  conditioning:
    enabled: true
    every_n_epochs: 5
```

| Chart group | Scalar tag prefix | Buckets |
| --- | --- | --- |
| Flow time | `tau/train/`, `tau/val/` | Five equal intervals from 0 to 1; internal boundaries start a new bucket |
| Action component | `component/train/`, `component/val/` | Translation (indices 0–2), rotation (3–5), gripper (6) |
| Action horizon | `horizon/train/`, `horizon/val/` | Five 10-step windows from 01–10 to 41–50 |

Each point is the mean squared velocity error in normalized action space across
all valid scalar targets in the bucket. Padding is excluded. Empty buckets and
skipped validation epochs have no point. `tensorboard.log_every_n_steps` affects
step metrics only, not these epoch aggregates.

Training metrics include batches evaluated as weights change; validation uses
fixed weights and reproducible noise and flow times. These diagnostics do not
change the training objective or checkpoint selection. Omitted switches default
to off. Disabling TensorBoard skips all diagnostic reductions.

### Conditioning sensitivity (validation only)

On epochs scheduled for **both** validation and conditioning, the probe swaps
both camera views together, then separately swaps the normalized robot state.
The instruction, target, noise, flow time and padding stay fixed. A seeded
permutation of the entire held-out split favors donors from other episodes.
With one episode, donors are half an episode away; a single-frame split is skipped.
This assumes the validation loader's sequential ordering.

Under **Custom Scalars → Conditioning sensitivity**, compare each shuffled loss
with the correct loss, then inspect the two loss gaps overall and in five flow-time
buckets. These validation-only plots are independent of `loss_by_tau`. A positive
**shuffled − correct** gap means replacing that input increased velocity MSE on
these frames. This is not a task-success metric, and swapping one input can also
create inconsistent camera/state pairs.

Each probe batch costs one extra VLM encoding and two extra action expert passes.
Only the original validation loss determines checkpoint selection.

Run the CPU tests with `uv run --locked python -m unittest discover -s tests`.
