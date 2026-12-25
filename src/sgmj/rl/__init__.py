"""The learning stack (Phases 3-4). Needs the `rl` extra, except collect.py.

collect.py   greedy plays, and every real choice is saved (done)
model.py     the player and the coach: ResNets over the 34 tiles
bc.py        behaviour cloning: learn to make greedy's moves
self_play.py hands against its newest self, older versions and greedy
ppo.py       learn from the money won and lost in those hands
"""
