# WM_MovingFL36_Latent_VAEGRU

**Phase 2 item `Latent_Dynamics_Model` - S-verification (works + converges on simple data) on Moving-FL36 (synthetic glyph video)**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| Latent_Dynamics_Model | M04 prediction.world_dynamics | self_supervised (reconstruction + latent prediction) | from_scratch | pass | 0.639 mean over 10 seeds (range 0.627 - 0.646) |

## Method

Frame VAE (64-d latent) + GRU latent transition driven by the actions; two observed frames, then 8 open-loop steps in latent space, decoded and compared with the true frames.

Paper: Latent dynamics models as in World Models (Ha & Schmidhuber 2018, arXiv:1803.10122) and PlaNet (Hafner et al. 2019, arXiv:1811.04551); here a minimal VAE + GRU

## Results (Moving-FL36 (FL36 object crops moving on a 64 x 64 canvas, 10 frames; 256 test sequences))

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| wm_latent | 777 | pass | rollout_skill_vs_copy | 0.640 | 20.352 -> 12.790 | 1.17 | eval_skill=0.640, eval_mse_model=390.838, eval_mse_copy_last=1086.370, steps=49584, peak_vram_gb=1.400, params=1630369 |
| wm_latent_s778 | 778 | pass | rollout_skill_vs_copy | 0.646 | 21.300 -> 12.685 | 1.17 | eval_skill=0.646, eval_mse_model=384.831, eval_mse_copy_last=1086.370, steps=50667, peak_vram_gb=1.400, params=1630369 |
| wm_latent_s779 | 779 | pass | rollout_skill_vs_copy | 0.640 | 22.018 -> 12.798 | 1.17 | eval_skill=0.640, eval_mse_model=390.785, eval_mse_copy_last=1086.370, steps=48446, peak_vram_gb=1.380, params=1630369 |
| wm_latent_s780 | 780 | pass | rollout_skill_vs_copy | 0.635 | 24.513 -> 12.941 | 1.17 | eval_skill=0.635, eval_mse_model=396.640, eval_mse_copy_last=1086.370, steps=47890, peak_vram_gb=1.380, params=1630369 |
| wm_latent_s781 | 781 | pass | rollout_skill_vs_copy | 0.641 | 22.366 -> 12.832 | 1.17 | eval_skill=0.641, eval_mse_model=390.154, eval_mse_copy_last=1086.370, steps=49310, peak_vram_gb=1.380, params=1630369 |
| wm_latent_s782 | 782 | pass | rollout_skill_vs_copy | 0.627 | 21.970 -> 12.920 | 1.17 | eval_skill=0.627, eval_mse_model=405.355, eval_mse_copy_last=1086.370, steps=49478, peak_vram_gb=1.380, params=1630369 |
| wm_latent_s783 | 783 | pass | rollout_skill_vs_copy | 0.640 | 21.229 -> 12.761 | 1.17 | eval_skill=0.640, eval_mse_model=390.685, eval_mse_copy_last=1086.370, steps=49368, peak_vram_gb=1.380, params=1630369 |
| wm_latent_s784 | 784 | pass | rollout_skill_vs_copy | 0.646 | 25.845 -> 12.844 | 1.17 | eval_skill=0.646, eval_mse_model=384.095, eval_mse_copy_last=1086.370, steps=48401, peak_vram_gb=1.380, params=1630369 |
| wm_latent_s785 | 785 | pass | rollout_skill_vs_copy | 0.635 | 21.889 -> 12.804 | 1.17 | eval_skill=0.635, eval_mse_model=396.567, eval_mse_copy_last=1086.370, steps=48375, peak_vram_gb=1.380, params=1630369 |
| wm_latent_s786 | 786 | pass | rollout_skill_vs_copy | 0.635 | 25.745 -> 13.025 | 1.17 | eval_skill=0.635, eval_mse_model=396.814, eval_mse_copy_last=1086.370, steps=48533, peak_vram_gb=1.380, params=1630369 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| wm_latent_model.pth | wm_latent | `c760cc93c18b9239d7f14c7bccb7e4881561d7ec01261fa696823bc94fa5a28b` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python wm_moving.py --model latent --name wm_latent --minutes 70
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
