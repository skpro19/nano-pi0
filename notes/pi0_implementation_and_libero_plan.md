# Simplified π₀ policy: implementation plan

**Goal:** Build a policy around a **frozen pretrained VLM** and train a **new action expert from random initialization**. First milestone: repeatable closed-loop success on one LIBERO-Spatial task.

## Architecture

```text
Camera frame + instruction ──► Frozen VLM ──► Visual + text tokens ─┐
Robot state + flow time ──────► Conditioning embeddings ──────────┼──► Action expert ──► Velocity per action
Noisy action chunk ───────────► Action token projections ──────────┘
```

The action expert is a small transformer: action tokens attend to VLM tokens via cross-attention. Train only the expert and its projections. Leave π₀-style shared attention out of v0.

## Steps

| Step | What to do | Done when |
| --- | --- | --- |
| **1. Replay a demo** | Replay an official LIBERO-Spatial demonstration from its matching simulator state. Check action order, gripper behavior, control rate, and observation/action alignment. | The simulator marks the replay as successful. |
| **2. Build training samples** | Pair each frame, instruction, and robot state with the next `H` actions starting at that frame. Split by episode before making chunks, drop chunks that cross episode boundaries, and fit normalization on training episodes only. | Samples are aligned and no episodes are shared across splits. |
| **3. Build the expert** | Connect the frozen VLM tokens to the action expert. Condition on robot state and flow time. Output one velocity vector per input action token. | A forward pass returns a velocity chunk with the same shape as the input action chunk. |
| **4. Train on one task** | Use the flow-matching recipe below. Overfit a handful of demos first, then train on the full one-task split. | The expert can fit the small subset before full training. |
| **5. Run closed-loop rollouts** | Sample a chunk, denormalize it, execute only the first few actions, then observe and replan. Use a fixed set of simulator initial states. | The policy succeeds repeatedly across initial states; report successes/trials. |
| **6. Scale to all 10 tasks** | Train jointly using each task’s instruction. Optionally compare with direct action regression to measure what flow matching contributes. | Report success per task and the mean across tasks. |

## Flow matching: training vs. inference

| | Recipe |
| --- | --- |
| **Training** | For normalized demo chunk `a`, sample Gaussian noise `z` of the same shape and `t` uniformly in `[0, 1]`. Feed the noisy chunk `(1 - t) * z + t * a` to the expert. Minimize mean squared error between the predicted velocity and `a - z`. |
| **Inference** | Start with Gaussian noise at `t = 0`. Use Euler steps to integrate the predicted velocity to `t = 1`. Denormalize the resulting action chunk before execution. |
