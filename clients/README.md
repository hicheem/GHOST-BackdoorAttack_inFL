# GHOST — Clients

> Part of the **[GHOST](../README.md)** official implementation — GAN-Harnessed Optimization for Strategic Backdoor Persistence in Non-IID Federated Learning.

This module contains the client-side logic for both benign and malicious participants in the federated learning simulation.

## Structure

```
clients/
├── benign/
│   └── benign_training.py     # Standard local SGD training loop
└── malicious/
    ├── maliciousClient.py     # Wraps AttackRunner; manages GAN init & DBA map
    ├── attack_runner.py       # Dispatches to per-attack train functions
    ├── _core_training.py      # Shared core backdoor training logic
    └── attacks/
        ├── ghost.py           # GHOST attack (anticipatory + GAN)
        ├── think_two.py       # Anticipatory attack (no GAN)
        ├── badsfl.py          # BadSFL (Scaffold FL backdoor)
        ├── basic.py           # Basic pattern injection
        ├── pisba.py           # PISBA (source-specified backdoor)
        ├── chameleon.py       # Chameleon (contrastive alignment)
        ├── dba.py             # DBA (distributed trigger shards)
        └── neurotoxin.py      # Neurotoxin (gradient masking)
```

## Benign Client

`benign_training.py` runs standard local training for a given number of epochs and returns the updated model to the FL aggregator.

## Malicious Client

`MaliciousClient` is instantiated once per FL run and reused across attack rounds:

1. **GAN initialization** — builds `DualD` GAN (or global-model-only variant) before the first attack round.
2. **DBA shard map** — when `attack_type = dba`, pre-assigns trigger shards to attacker IDs.
3. **`train()`** — delegates to `AttackRunner.run()` which routes to the correct attack module.

## Adding a New Attack

1. Create `attacks/my_attack.py` with a `train(hlpr, epoch, model, optimizer, train_loader, gan)` signature.
2. Register it in `attack_runner.py` under the routing dict.
3. Add the attack name to the CSV `attack_type` column.
