"""D. Training in float16, and three settings that go with it: the training math on the GPU.

    OPT_FP16=1             the training step runs in float16 (a labeled variant: the arithmetic differs)
    OPT_CHANNELS_LAST=1    the network keeps its numbers in the channels-last layout
    OPT_CUDNN_BENCHMARK=1  cuDNN times its convolution algorithms once and keeps the fastest
    OPT_FUSED_ADAM=1       Adam updates all the weights in one fused operation

With every switch off nothing in this file runs: custom_agents/action.py takes its own,
original lines.

OPT_FP16. The forward pass and the loss of the training step run under torch.autocast in
float16, so the convolutions work on 16-bit numbers, which a T4's tensor cores multiply much
faster than 32-bit ones. The weights stay 32-bit, and so does the guess that picks each move.

Small gradients would round to zero in 16 bits. So the loss is multiplied by a large factor
before the backward pass, and the gradients are divided by it again before the weights are
updated: that is PyTorch's gradient scaler. If a scaled gradient overflows instead, the
scaler skips that one update and halves its factor.

The lines from zero_grad() to the metrics are the lines of _train_action_model in
custom_agents/action.py, in the same order, so the two can be read side by side.

The other three are settings of the model and the optimizer, so they are put on once, right
after the agent has built them (apply_build_settings), and they hold for the training step
and for the guess alike. None of them changes what is computed, only how: the results can
differ in the last digits, because the sums are taken in another order. In the first look on
a T4 they made the training step faster together with OPT_FP16 and slower without it
(docs/plan.md, "What the T4 has shown so far").
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_common import env_flag
from prof import PROF


def fp16_on():
    """Is the float16 training step switched on (OPT_FP16=1)?"""
    return env_flag("OPT_FP16", False)


def channels_last_on():
    """Is the channels-last layout switched on (OPT_CHANNELS_LAST=1)?"""
    return env_flag("OPT_CHANNELS_LAST", False)


def cudnn_benchmark_on():
    """Is cuDNN's autotuning switched on (OPT_CUDNN_BENCHMARK=1)?"""
    return env_flag("OPT_CUDNN_BENCHMARK", False)


def fused_adam_on():
    """Is the fused Adam update switched on (OPT_FUSED_ADAM=1)?"""
    return env_flag("OPT_FUSED_ADAM", False)


def build_settings_on():
    """Is any of the three settings on that are put on when the model is built?"""
    return channels_last_on() or cudnn_benchmark_on() or fused_adam_on()


class Contiguous(nn.Module):
    """Puts a tensor back in the plain layout (a copy when it is channels-last)."""

    def forward(self, x):
        return x.contiguous()


def apply_build_settings(agent):
    """Put the settings that are switched on onto the model and the optimizer just built.

    action.py calls this right after its own lines have built agent.action_model and
    agent.optimizer: at the first move and again at every new level.
    """
    # On a GPU the agent wraps its model with torch.compile. The settings go on the model itself.
    model = getattr(agent.action_model, "_orig_mod", agent.action_model)
    if cudnn_benchmark_on():
        # cuDNN tries its algorithms on the first batch of each size and keeps the fastest.
        torch.backends.cudnn.benchmark = True
    if channels_last_on():
        # The weights of the convolutions change their layout in memory, and with them every
        # tensor that flows between the layers: the agent's screens still arrive in the plain
        # layout, and what the first convolution hands on is channels-last. The model flattens
        # the pooled features with .view(), which a channels-last tensor does not allow, so
        # one step after the pool puts them back in the plain layout. The values and their
        # order are unchanged.
        model.action_pool = nn.Sequential(model.action_pool, Contiguous())
        model.to(memory_format=torch.channels_last)
    if fused_adam_on():
        # The same optimizer with the same settings, plus fused=True. Nothing has been
        # trained yet, so there is no state to carry over.
        old = agent.optimizer
        agent.optimizer = type(old)(agent.action_model.parameters(), **{**old.defaults, "fused": True})


def scaler_for(agent):
    """The gradient scaler that belongs to the agent's optimizer.

    It is kept on the optimizer, so the new optimizer the agent builds for a new level
    starts with a new scaler.
    """
    scaler = getattr(agent.optimizer, "goose_scaler", None)
    if scaler is None:
        scaler = agent.optimizer.goose_scaler = torch.amp.GradScaler(agent.device.type)
    return scaler


def train_step(agent, states, action_indices, rewards):
    """One training step in float16, on the batch action.py has just built.

    action.py has already started the "train_step" timer; this stops it. Like the lines it
    stands in for, it returns nothing.
    """
    scaler = scaler_for(agent)
    agent.optimizer.zero_grad()

    with torch.autocast(agent.device.type, dtype=torch.float16):
        # Forward pass - unified action space
        combined_logits = agent.action_model(states)  # (batch, 4101)

        # Single unified loss (PyTorch computes this one in 32-bit even here)
        selected_logits = combined_logits.gather(1, action_indices.unsqueeze(1)).squeeze(1)
        main_loss = F.binary_cross_entropy_with_logits(selected_logits, rewards)

        # Mean-sigmoid confidence bonus, as in action.py
        all_probs = torch.sigmoid(combined_logits)
        action_probs = all_probs[:, :5]
        coord_probs = all_probs[:, 5:]

        action_confidence = action_probs.mean()
        coord_confidence = coord_probs.mean()

        action_conf_coeff = 0.0001
        coord_conf_coeff = 0.00001

        total_loss = main_loss - action_conf_coeff * action_confidence - coord_conf_coeff * coord_confidence

    # Backward pass, with the gradient scaler around it
    scaler.scale(total_loss).backward()
    scaler.step(agent.optimizer)   # divides the gradients by the factor, then optimizer.step()
    scaler.update()
    PROF.toc("train_step")  # [PROF]

    if agent.log_metrics and agent.action_counter % 100 == 0:
        agent.writer.add_scalar('Training/total_loss', total_loss.item(), agent.action_counter)
        agent.writer.add_scalar('Training/main_loss', main_loss.item(), agent.action_counter)
        agent.writer.add_scalar('Training/action_confidence', action_confidence.item(), agent.action_counter)
        agent.writer.add_scalar('Training/coord_confidence', coord_confidence.item(), agent.action_counter)
        agent.writer.add_scalar('Training/action_confidence_coeff', action_conf_coeff, agent.action_counter)
        agent.writer.add_scalar('Training/coord_confidence_coeff', coord_conf_coeff, agent.action_counter)
        accuracy = ((torch.sigmoid(selected_logits) > 0.5) == rewards).float().mean()
        agent.writer.add_scalar('Training/accuracy', accuracy.item(), agent.action_counter)
        agent.writer.add_scalar('Training/grad_scale', scaler.get_scale(), agent.action_counter)
