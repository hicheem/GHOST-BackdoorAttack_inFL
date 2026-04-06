# GHOST — Synthesizers

> Part of the **[GHOST](../README.md)** official implementation — GAN-Harnessed Optimization for Strategic Backdoor Persistence in Non-IID Federated Learning.

Synthesizers generate the backdoor trigger patterns that are stamped onto poisoned samples during training.

## Structure

```
synthesizers/
├── synthesizer.py            # Abstract base class
├── pattern_synthesizer.py    # Fixed-pattern trigger (basic, neurotoxin, chameleon)
├── dba_synthesizer.py        # Distributed trigger shards (DBA)
```

## Attack → Synthesizer Mapping

| Attack | Synthesizer |
|--------|-------------|
| `ghost`, `basic`, `pisba`, `badsfl` | `PatternSynthesizer` |
| `dba` | `DBASynthesizer` |
| `chameleon`, `neurotoxin`, `think_two` | `PatternSynthesizer` |

## Base Interface

```python
class Synthesizer:
    def make_backdoor_batch(self, batch, test=False, attack=True):
        """Stamps trigger onto batch and sets labels to target class."""
        ...
```

## Adding a New Synthesizer

1. Subclass `Synthesizer` and override `make_backdoor_batch`.
2. Register it in `utils/helper.py` in the synthesizer init logic.
