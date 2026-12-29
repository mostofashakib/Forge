"""Software repair: attempts at a seeded fault, checked by a verifier the agent cannot reach.

One owner per decision:
  - trees:    file trees, change sets, and archives
  - tasks:    task files, approved revisions, and the public view of a task
  - approval: whether a task is fit to approve
  - rollout:  the agent's attempts and their lineage
  - intake:   whether a submission stays inside its scope
  - checks:   whether one check passed
  - decision: the verdict and the reward
  - verifier: running the checks against a clean baseline
  - dataset:  which verified attempts become training rows, and the rows
"""
