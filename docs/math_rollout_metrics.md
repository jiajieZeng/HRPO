# Math Rollout Metrics

This pipeline now records both the original token-level metrics and four hidden-state structure metrics during rollout.

It also stops generating every `mean_pool_after_pca` variant. The removed variants are:

- `pca_before_mean_pool`
- `pca_before_newline_mean_pool`
- `stride_k_after_pca`
- `question_shared_pca`
- `question_shared_pca_before_mean_pool`
- `question_shared_pca_before_newline_mean_pool`
- Plot variants derived from those two "after PCA then pool" paths
- Plot variants derived from `stride` and `shared_raw`

## Main output files

- `summary.json`
  Full rollout output. Contains every question, every answer, text, token metrics, hidden-state metrics, hidden-state artifact paths, and per-question projection file paths.
- `analysis_metrics.json`
  Compact per-question metric manifest for downstream comparison across a small set of questions.
- `questions/question_xxxxx/question_record.json`
  Full record for one question.
- `questions/question_xxxxx/answers/answer_xx/answer_record.json`
  Full record for one sampled answer.

## Metrics recorded for each answer

Each answer now has two metric groups.

### 1. `token_metrics`

These are the original token-level rollout metrics:

- `l2_consecutive`
- `cosine_consecutive`
- `js_divergence_consecutive`
- `token_entropy`
- `token_top5_entropy`
- `token_nll`
- `l2_mean`
- `cosine_mean`
- `js_divergence_mean`
- `entropy_mean`
- `top5_entropy_mean`
- `nll_mean`
- `perplexity`

### 2. `hidden_state_metrics`

These are the new hidden-state structure metrics, computed twice:

- `raw`
  Computed directly on the full response hidden-state matrix with shape `response_tokens x hidden_size`.
- `mean_pool`
  Computed again after fixed-size mean pooling with `segment_size = mean_pool_size`.

Each of those two scopes records:

- `point_count`
- `hidden_size`
- `entropy`
- `effective_rank`
- `anisotropy`
- `intrinsic_dimension`

`mean_pool` also records:

- `segment_size`
- `raw_point_count`
- `consecutive_cosine_distance_sum`
- `endpoint_mean_cosine_distance_to_other_answers`

## Aggregates

The pipeline also writes aggregated metrics at two levels:

- `question_record.json`
  `aggregate_token_metrics` and `aggregate_hidden_state_metrics`, averaged across the answers of that question.
- `summary.json`
  `aggregate_token_metrics` and `aggregate_hidden_state_metrics`, averaged across the whole rollout.

For hidden-state aggregates, both `raw` and `mean_pool` scopes include:

- mean of `entropy`
- mean of `effective_rank`
- mean of `anisotropy`
- mean of `intrinsic_dimension`
- `point_count_mean`
- `point_count_min`
- `point_count_max`

`mean_pool` aggregates also include `segment_size`.
They also include:

- `consecutive_cosine_distance_sum_mean`
- `endpoint_mean_cosine_distance_to_other_answers_mean`

## Trajectory projection files still generated

Per-answer:

- `mean_pool_before_pca`
- `newline_mean_pool_before_pca`

Per-question shared projections:

- `question_shared_mean_pool_before_pca`
- `question_shared_newline_mean_pool_before_pca`

These are still for visualization and trajectory comparison. The four new hidden-state metrics are not computed in PCA space.
