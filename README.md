# Household item finding prototype

A semester project to help blind people find their own household items.
The current ML prototype identifies a person's item among object crops supplied by the perception team.

```text
Perception: find objects → ML: which one is yours? → distance and audio/haptic guidance
```

This checkout contains the ML work. The phone, perception, and guidance components still need to be connected.

## Start here

| I want to… | Read |
|---|---|
| Set up the project and try it on photos | [ML quick start](ml/README.md) |
| Connect the perception team's output | [Integration guide](ml/docs/integration.md) |
| Call recognition from C++ or a phone | [HTTP API](ml/docs/http-api.md) |
| Understand the model choices and results | [Results](ml/docs/results.md) |
| Run the experiments | [Evaluation guide](ml/docs/evaluation.md) |
| See completed work and remaining tasks | [Project status](ml/docs/status.md) |
| Understand the previous work | [Research background](ml/docs/research.md) |

The prototype runs in Python. Downloaded data, model weights, personal-item databases, and generated outputs are kept out of Git. Small snapshots of the measured results are in [`ml/results/`](ml/results/).
