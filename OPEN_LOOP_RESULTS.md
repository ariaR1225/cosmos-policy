# Open-Loop Eval Results

Reference variant for drift columns: `baseline_10`. `drift_*` is computed only when the variant ran on the same observation set.

- `L1_arm_first16` / `L1_grip_first16`: mean absolute error vs ground-truth teleop, on the first 16 of the 50-step chunk (what the robot actually executes per query). Arm dims are 0–5 and 7–12; gripper dims are 6 and 13.
- `cos_first16`: mean cosine similarity between predicted and ground-truth action vectors.
- `jerk_chunk`: RMS of the second temporal difference over the chunk — smaller is smoother.
- `drift_L1` / `drift_cos`: same metrics computed against the *reference* variant's prediction, isolating the change the optimization induces (not the policy's intrinsic error).

| variant | n | L1_arm_first16 | L1_grip_first16 | cos_first16 | jerk_chunk | drift_L1 | drift_cos |
|---|---|---|---|---|---|---|---|
| baseline_1 | 21 | 0.0085 | 0.0117 | 0.9998 | 0.0103 | 0.0027 | 1.0000 |
| baseline_10 | 21 | 0.0084 | 0.0122 | 0.9997 | 0.0095 | 0.0000 | 1.0000 |
| baseline_2 | 21 | 0.0085 | 0.0117 | 0.9998 | 0.0103 | 0.0027 | 1.0000 |
| baseline_5 | 21 | 0.0084 | 0.0122 | 0.9997 | 0.0095 | 0.0009 | 1.0000 |
| action_only_10 | 21 | 0.0084 | 0.0122 | 0.9997 | 0.0095 | 0.0000 | 1.0000 |
| combined_10 | 21 | 0.0083 | 0.0121 | 0.9997 | 0.0040 | 0.0023 | 1.0000 |
| dit_cache_07_10 | 21 | 0.0085 | 0.0122 | 0.9997 | 0.0101 | 0.0023 | 1.0000 |
| dit_cache_10 | 21 | 0.0085 | 0.0122 | 0.9997 | 0.0099 | 0.0021 | 1.0000 |
| fp8_10 | 21 | 0.0119 | 0.0143 | 0.9996 | 0.0214 | 0.0079 | 0.9999 |
| smooth_10 | 21 | 0.0082 | 0.0121 | 0.9997 | 0.0039 | 0.0014 | 1.0000 |
