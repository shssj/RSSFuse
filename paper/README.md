# Paper results and reproducibility

Tables 1 and 2 use **three independent 10,000-step RSSFuse checkpoints** (seeds 42, 123 and 3407). Predictions were scored separately for each seed. The reported mean and, for restoration, sample standard deviation are calculated from those scores.

## Download the inference weights

| Seed | Step | Weights |
| --- | ---: | --- |
| 42 | 10,000 | [seed_42_10000.pth](../weights/paper/seed_42_10000.pth) |
| 123 | 10,000 | [seed_123_10000.pth](../weights/paper/seed_123_10000.pth) |
| 3407 | 10,000 | [seed_3407_10000.pth](../weights/paper/seed_3407_10000.pth) |

Each file contains a PyTorch model state dictionary. [Checkpoint fingerprints](data/checkpoints.csv) identify both the original training snapshots and the released inference files. Export preserved the model tensors and omitted optimizer, scheduler and random-number-generator state. The [5,000-step seed-42 weights](../weights/RSSFuse.pth) remain available for the earlier run.

## Recompute the paper tables from the archived scores

From the repository root, run:

~~~bash
python paper/verify.py
~~~

This standard-library check validates file hashes, matches each available image-level score to its locked input hash, and recomputes all 198 fusion entries and 60 restoration entries at the precision printed in the paper. It also prints the three-dataset fusion means and sample standard deviations. It runs on CPU without downloading source images.

| Record | Contents |
| --- | --- |
| [Test image pairs](../evaluation/manifests/test_images.csv) and [test cases](../evaluation/manifests/test_cases.csv) | 99 FMB, 44 LLVIP and 31 M³FD pairs, with identifiers and input hashes |
| [RSSFuse per-image scores](data/RSSFuse/) | The original CSV for each seed, with six fusion metrics, visible PSNR/SSIM and infrared PSNR/SSIM |
| [Baseline records](data/baselines/) | Per-image fusion metrics for ReCoFuse, SHIP, LRRNet, MRFS, Text-IF and U2Fusion. For SpeciFuse, OmniFuse, CrossFuse and DCEvo the available source records are [dataset-by-condition means](data/baselines/condition_means.csv) |
| [Table 1](data/table1.csv) and [Table 2](data/table2.csv) | Values at the manuscript's displayed precision |
| [Source score fingerprints](data/source_fingerprints.csv) | SHA-256 of the source CSV or workbook from which each public score file derives |

Each RSSFuse CSV has 1,740 cases: 174 pairs evaluated under ten input conditions. Tables 1 and 2 use the **1,566 cases with added degradation** per seed (DEG9). Average image scores within each dataset and condition, then give the nine conditions equal weight. For cross-dataset results, give FMB, LLVIP and M³FD equal weight within each seed before averaging seeds. Treat identifiers such as FMB's `01049` as text to preserve their leading zeros.

## Run inference and score the locked test set

Obtain the source images from the dataset providers and follow the [test-set preparation instructions](../evaluation/README.md) to generate or verify the locked inputs. From the repository root, run the evaluator for each checkpoint, for example:

~~~bash
python evaluate.py --data-root data/test --weights weights/paper/seed_42_10000.pth --output runs/seed42_10k
python evaluate.py --data-root data/test --weights weights/paper/seed_123_10000.pth --output runs/seed123_10k
python evaluate.py --data-root data/test --weights weights/paper/seed_3407_10000.pth --output runs/seed3407_10k
~~~

The archived scores come from the original formal runs. Re-evaluation on another software or hardware stack can produce small numerical differences. See the [training and reproduction guide](../REPRODUCE.md) for the software environment and training procedure.
