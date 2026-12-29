# Interview Questions

1. **What is data drift?** Input feature distributions change from training.
2. **What is prediction drift?** Model output distributions change.
3. **Why use KS test?** It compares empirical feature distributions.
4. **What does KS statistic mean?** Maximum difference between cumulative distributions.
5. **What is PSI?** Distribution divergence using binned proportions.
6. **How is PSI computed?** Sum normalized bin differences multiplied by log ratios.
7. **How does ModelWatch create a baseline?** It stores training feature arrays.
8. **What dataset is used?** Iris, for reproducible public demo data.
9. **What model is trained?** RandomForestClassifier.
10. **How are versions assigned?** Incremental v1, v2 IDs.
11. **How does rollback work?** Activate an older registered version.
12. **How are accuracy labels handled?** Test accuracy is stored with each version.
13. **What is missing value detection?** Uploaded CSV null counts are returned.
14. **How validate a dataset?** Read as CSV, require non-empty data.
15. **What is prediction drift monitoring?** Track prediction class distributions over time.
16. **What is feature importance?** Model-derived variable contribution ranking.
17. **How could SHAP be added?** Generate per-feature local/global explanations.
18. **Why keep model and code versions together?** Reproduction and rollback require both.
19. **What bottleneck exists in memory registry?** Lost state and no horizontal sharing.
20. **How should PostgreSQL fit?** Store versions, metrics, datasets and alerts.
21. **How should MLflow fit?** Track experiments and artifact locations.
22. **What is a drift alert threshold?** A configurable PSI or KS cutoff.
23. **What false positive risk exists?** Drift can occur without user-impacting degradation.
24. **How should retraining be controlled?** Human approval or gated pipeline criteria.
25. **How validate retrained models?** Offline holdout comparison and shadow deployment.
26. **How scale monitoring?** Batch windowed feature distributions asynchronously.
27. **What is data leakage?** Test or future data influences training.
28. **How does ModelWatch avoid it?** Train/test split is fixed and stratified.
29. **How should credentials be managed?** Environment variables and secret manager.
30. **What is the next production step?** Persistent artifacts, MLflow, Evidently reports and scheduled streams.
