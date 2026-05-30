# Data

The benchmark data in `challenge/` is generated locally by:

```bash
python scripts/generate_dataset.py --output data/challenge
```

The generator is deterministic by default. It creates three short videos plus
ground-truth boxes in JSON and CSV form.
