"""D. Training in float16: the agent's training step on the GPU's tensor cores.

    OPT_FP16=1    the training step runs in float16 (a labeled variant: the arithmetic differs)

With the switch off nothing in this file runs: custom_agents/action.py takes its own,
original lines.

What the switch changes. The forward pass and the loss of the training step run under
torch.autocast in float16, so the convolutions work on 16-bit numbers, which a T4's tensor
cores multiply much faster than 32-bit ones. The weights stay 32-bit, and so does the guess
that picks each move.

Small gradients would round to zero in 16 bits. So the loss is multiplied by a large factor
before the backward pass, and the gradients are divided by it again before the weights are
updated: that is PyTorch's gradient scaler. If a scaled gradient overflows instead, the
scaler skips that one update and halves its factor.

The lines from zero_grad() to the metrics are the lines of _train_action_model in
custom_agents/action.py, in the same order, so the two can be read side by side.
"""
import torch
import torch.nn.functional as F

from eval_common import env_flag
from prof import PROF


def fp16_on():
    """Is the float16 training step switched on (OPT_FP16=1)?"""
    return env_flag("OPT_FP16", False)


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
