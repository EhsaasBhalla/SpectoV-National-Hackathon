# INFERA Model Card

- **Challenge:** SenseFusion — SNH-AI-04
- **Tagline:** Perception Beyond Sensor Failure.
- **Supported profiles:** cmht-core3, cmht-exact6
- **Frozen test macro F1 (supported classes):** 0.3864
- **Frozen test count-bucket accuracy:** 0.7388
- **Frozen test ECE:** 0.0553
- **Masked latent cosine similarity:** 0.8574
- **Masked descriptor MAE:** 0.0623 (reduction -18.89%)
- **Label provenance:** `manual_lidar_tracklet` (LiDAR-detected 3D tracklet projections; missing-LiDAR evaluations cannot validate objects unseen by LiDAR).
- **Limitations:** Trained/evaluated on audited CMHT drives; asynchronous night-rain streams are masked unless explicitly enabled.