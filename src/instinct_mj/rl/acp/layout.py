"""Process-wide layout of ACP state, actions and observations."""

import os

import torch

ARTICULATED_WRISTS = os.environ.get("ACP_ARTICULATED_WRISTS") == "1"
NUM_JOINTS = 29 if ARTICULATED_WRISTS else 23
PROPRIO_LAYOUT = (3, 3, NUM_JOINTS, NUM_JOINTS, NUM_JOINTS)
PROPRIO_STEP_DIM = sum(PROPRIO_LAYOUT)
PROPRIO_HIST_STEPS = 5


def flatten_proprio_history(history: torch.Tensor) -> torch.Tensor:
    """Flatten each term's history before concatenating, as in the env."""
    return torch.cat([term.flatten(1) for term in history.split(PROPRIO_LAYOUT, dim=-1)], dim=-1)
