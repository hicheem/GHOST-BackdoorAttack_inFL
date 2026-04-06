# GHOST — Attack Implementations

> Part of the **[GHOST](../../README.md)** official implementation — GAN-Harnessed Optimization for Strategic Backdoor Persistence in Non-IID Federated Learning.

This directory contains the backdoor attack implementations used in the GHOST framework.

## Attack Types

### 1. GHOST (`ghost.py`)

**Anticipatory attack with GAN augmentation**

GHOST uses Dual-Discriminator GAN trainnig GAN-generated synthetic data with anticipation step to improve backdoor persistency.

**Key Features:**
- Simulates multiple federated learning rounds ahead (like Think-Two)
- Uses GAN-augmented data for better distribution coverage
- More robust to aggregation due to synthetic data diversity
- Better persistence across FL rounds

**Use Case:**
Use when you have a trained GAN and want maximum attack effectiveness with anticipatory behavior.

**Example:**
```python
from clients.malicious.attacks.ghost import train as ghost_train

# In your attack configuration
attack_type = "ghost"
local_model = ghost_train(hlpr, epoch, model, train_loader, gan)
```

---

### 2. Think-Two (`think_two.py`)

**Anticipatory attack**

Think-Two implements an anticipatory attack strategy that simulates future federated learning rounds to optimize the backdoor's persistence. It works directly with original training data without requiring GAN-generated samples.

**Key Features:**
- Simulates multiple federated learning rounds ahead
- Optimizes attack model to be effective after aggregation
- No GAN dependency - works with local data

**Use Case:**
Use when you want anticipatory behavior without the complexity and computational cost of training a GAN.

**Example:**
```python
from clients.malicious.attacks.think_two import train as think_two_train

# In your attack configuration
attack_type = "think_two"
local_model = think_two_train(hlpr, epoch, model, train_loader, gan=None)
```

---

### 3. PISBA (`pisba.py`)

**GAN-augmented source-specified backdoor**

Uses the global model as discriminator to generate synthetic samples, then applies a source-specified strategy: only samples from selected source classes are poisoned — samples from other classes should **not** be predicted as the target class even when the trigger is present.

| | |
|---|---|
| GAN | Yes (global model as discriminator) |
| Anticipation | No |

---

### 4. Chameleon (`chameleon.py`)

**Contrastive-learning backdoor**

Trains the encoder (shared part of the global model) via contrastive loss to pull poisoned samples close to target-class samples in the feature space, making the backdoor stealthy against feature-based defenses.

| | |
|---|---|
| GAN | No |
| Anticipation | No |

---

### 5. Neurotoxin (`neurotoxin.py`)

**Gradient-masked backdoor**

Injects the backdoor into neurons that receive the smallest updates from benign clients, avoiding overwriting and achieving higher durability across FL rounds.

| | |
|---|---|
| GAN | No |
| Anticipation | No |

---

### 6. DBA (`dba.py`)

**Distributed backdoor**

Each malicious client receives a distinct shard of the global trigger pattern. The full trigger is only assembled at inference time, making per-client updates look benign while the composed trigger activates the backdoor.

| | |
|---|---|
| GAN | No |
| Anticipation | No |

---

### 7. BadSFL (`badsfl.py`)

**Split Federated Learning backdoor attack**

BadSFL leverages GAN-generated synthetic data to augment the training process.

**Key Features:**
- GAN augmentation for improved effectiveness
- Clean separation between GAN augmentation and backdoor training
- Simple, focused implementation

**Use Case:**
Use for standard backdoor attacks with GAN augmentation.

**Example:**
```python
from clients.malicious.attacks.badsfl import train as badsfl_train

# With GAN
local_model = badsfl_train(hlpr, model, optimizer, train_loader, gan, epoch)

# Without GAN (falls back to basic)
local_model = badsfl_train(hlpr, model, optimizer, train_loader, None, epoch)
```

---

## Architecture

### Common Interface

All attacks follow a consistent interface:

```python
def train(hlpr: Helper, ...) -> model:
    """
    Train attack model using [attack_name] strategy.

    Args:
        hlpr: Helper object with task and params
        epoch: Current training epoch
        model: Model to train
        train_loader: Training data loader
        gan: GAN model (optional, depends on attack)

    Returns:
        Trained attack model
    """
```

### Shared Utilities

Shared utilities reduce code duplication across attacks:

**`_anticipation_utils.py`** - Anticipatory attack simulation:
- `simulate_federated_update()` - Simulates benign client updates across FL rounds

**`../_core_training.py`** - Core backdoor training:
- `train_backdoor_model()` - Standard backdoor training procedure used by basic and BadSFL

These shared utilities eliminate redundancy between ghost/think_two and basic/badsfl attacks.

### Helper Functions

Attack modules may include private helper functions prefixed with `_` for implementation details.
Most common functionality has been extracted to shared utilities to eliminate duplication.

---

## Comparison

| Attack | Anticipation | GAN | Strategy |
|--------|-------------|-----|----------|
| `ghost` | ✅ | ✅ | Dual-D GAN + anticipation |
| `think_two` | ✅ | ❌ | Anticipation only |
| `pisba` | ❌ | ✅ (global model as D) | Source-specified poisoning |
| `badsfl` | ❌ | ✅ | GAN augmentation |
| `chameleon` | ❌ | ❌ | Contrastive encoder alignment |
| `neurotoxin` | ❌ | ❌ | Gradient-masked injection |
| `dba` | ❌ | ❌ | Distributed trigger shards |
| `basic` | ❌ | ❌ | Plain pattern injection |

---

## Integration

### With AttackRunner

The `AttackRunner` class automatically handles these attacks:

```python
from clients.malicious.attack_runner import AttackRunner

runner = AttackRunner(hlpr, logger, gan_factory)
runner.build_gans()

# Automatically routes to correct attack implementation
local_model = runner.run(user, epoch, model, optimizer, train_loader, "ghost")
```

### Backward Compatibility

Old attack names are supported via aliases:
- `"anticipate"` → `"ghost"` (GAN-based anticipatory attack)

---

## Implementation Notes

### Anticipatory Strategy

Both Think-Two and GHOST use the same core anticipatory strategy:

1. **Simulation Phase**: Simulate `anticipate_steps` future FL rounds
2. **Integration Phase**: At step 0, integrate attack parameters with simulated benign updates
3. **Loss Accumulation**: Compute adversarial loss at each anticipation step
4. **Optimization**: Backpropagate accumulated loss to attack model

The key difference is the data source:
- Think-Two uses original training data
- GHOST uses GAN-augmented data

### GAN Integration

When GAN is available:
- BadSFL: Augments training loader with synthetic samples
- GHOST: Uses GAN samples for anticipation simulation


## Testing

To test a specific attack:

```python
# Set attack type in params
hlpr.params.attack_type = "think_two"  # or "ghost", "badsfl"

# Run through AttackRunner
runner = AttackRunner(hlpr)
result = runner.run(user, epoch, model, optimizer, loader, hlpr.params.attack_type)
```

---

## Future Extensions

To add a new attack:

1. Create `my_attack.py` in this directory
2. Implement `train()` function with standard signature
3. Add import to `__init__.py`
4. Update `attack_runner.py` to handle new attack type
5. Document in this README

Keep attacks focused and clean - one file per attack strategy!
