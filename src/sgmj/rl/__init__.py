"""The learning stack (Phases 3-4). Needs the `rl` extra, except collect.py.

    collect.py   greedy plays, and every real choice is saved (done)
    model.py     ResNet over the 34 tiles, with masked moves (done; the value head comes in Phase 4)
    bc.py        behaviour cloning: learn to make greedy's moves (done)

Planned for Phase 4:
    rollout.py   CPU actor processes -> trajectory buffer
    ppo.py       GAE + clipped PPO loss + entropy bonus
    league.py    frozen-snapshot opponent pool
    oracle.py    oracle guiding: hidden info visible early, annealed to zero
"""
