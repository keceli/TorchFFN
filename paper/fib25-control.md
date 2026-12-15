# FIB-25 released-weight control on Aurora

On December 15, 2026, job 9208446 ran TorchFFN inference on the 250³
training_sample2 volume using Google's model.ckpt-27465036. The reference
is the supplied sample-training2.npz scored against the same ground truth.
Lower values are better. VOI uses natural logarithms.

| Metric | Supplied segmentation | Released weights in TorchFFN | Training run evaluated by 9201978 |
|---|---:|---:|---:|
| Legacy adapted Rand error | 0.09728814 | 0.09728874 | 0.31410230 |
| Distinct-pair adapted Rand error | 0.15736558 | 0.15735819 | 0.45875460 |
| VOI | 1.259488 | 1.259525 | 2.191837 |
| VOI split | 0.622899 | 0.622928 | 1.242910 |
| VOI merge | 0.636589 | 0.636597 | 0.948928 |

The control took 129 seconds for loading, seeding and inference on one XPU
tile and 155 seconds in total. These results establish close agreement on
one public example. They do not establish voxel identity, generalization
to the paper's full benchmark, or convergence from scratch.

## Repeat the control

From local main with TensorFlow installed, export the released checkpoint.

```bash
python -m examples.export_fib25 ../GoogleFFN/models/fib25/model.ckpt-27465036 released.pth
```

The export targets the Aurora preactivation FFN3D variant. Its engine adds
the seed logits once. The standard main FFN3D has a different stem and
activation order and cannot load this file. The export includes a fixed
33³ input and expected update for the CPU preflight comparison.

The tested export and isolated evaluator remain on Aurora. To repeat the
run with that export, execute the following on Aurora.

```bash
cd /home/keceli/datascience_keceli/FFN/runs/control-27465036
qsub -v CHECKPOINT="$PWD/released.pth" scripts/aurora/evaluate.pbs
```

Under the same project's runs/evaluation/9208446.* directory, source.tar
contains the exact evaluator, checkpoint.pth contains the converted weights,
and comparison.json and inputs.sha256 identify the results and inputs.
The control uses a separate loader path for the released weights and
leaves trainer recurrence validation in the active checkout unchanged.

Compare both split and merge VOI over the 90k–300k checkpoint series
before changing training. If progress plateaus, compare archived coordinate
order against replacement sampling with matched initialization, updates,
augmentation and evaluation settings.
