"""``instinct-train`` for the ACP tasks (the task id picks the env / runner cfg defaults, everything else is a CLI override)::

    uv run --no-sync python -m instinct_mj.scripts.acp.train_on_dataset Instinct-ACP-Track-G1-v1 --agent.run-name <desc>

Another dataset folder: ``--env.dataset <dir>``. Hyperparameters: ``--agent.<field>`` (``rl/acp/config.py``), env options: ``--env.<field>``
(``acp_env_cfg.AcpTrackEnvCfg``); ``--help`` after the task id lists them with their defaults.
Set ``ACP_ARTICULATED_WRISTS=1`` before launch for the 29-joint model (a module constant of the layout). Use sidecars produced with
``label_contacts --articulated-wrists`` and a checkpoint with the matching joint layout if resuming.
"""

from instinct_mj.scripts.instinct_rl.train import main

main()
