# Component boundaries

Teacher API → RPent planner calls → frozen perception / π0.5 / LIBERO-PRO → raw episodes.
Independent simulator verdict → filtering / grouped splits → student SFT → online PPO → paired evaluation.

Only the high-level planner is trained. Success labels and simulator privileged state are evaluator-only.
AgenticRoboRL supplies the native multi-turn PPO/LOO controller; CPU minimal harness uses fake models
and a fake trainer and provides no evidence of robot ability. Recording, masks and split adapters will
be added when real upstream traces are available, rather than inventing a competing harness now.
