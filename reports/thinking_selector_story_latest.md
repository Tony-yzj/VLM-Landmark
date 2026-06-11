# Thinking With Images Story Report

- generated_at: 2026-04-27T12:41:00
- summary_path: /mnt/d/yzj/deepseek-r1/finetune/train/thinking-test/runs/selector_eval_c15_all12_k6_nooracle_eval5_20260427_121849/summary.json
- run_name: selector_eval_c15_all12_k6_nooracle_eval5_20260427_121849
- num_samples: 5
- valid_nme_samples: 5
- mean_nme: 0.03246807800873244
- median_nme: 0.027566724346807268
- avg_selected_views: 6.0
- avg_used_views: 6.0
- selector_max_new_tokens: None
- avg_selector_new_tokens: None
- selector_hit_max_tokens_rate: None
- nme_p25/p50/p75: 0.024725 / 0.027567 / 0.036722

## Parse Source Distribution
- none: 5

## Selected Set Distribution (Top 10)
- 5x: p020_b_f0,p020_b_f1,p025_b_f0,p025_b_f1,p030_b_f0,p030_b_f1
- unique_selected_set_count: 1

## Sample Cases
### Case 5
- image_path: /mnt/d/yzj/deepseek-r1/finetune/dataset/ibug/helen/trainset/1541108261_1.jpg
- nme: 0.022562497995750917
- selected_views: p020_b_f0, p020_b_f1, p025_b_f0, p025_b_f1, p030_b_f0, p030_b_f1
- used_views: p020_b_f0, p020_b_f1, p025_b_f0, p025_b_f1, p030_b_f0, p030_b_f1
- parse_source: None
- keep_keys: 
- drop_keys: 
- selector_new_tokens: None
- selector_output: DECIDE: p020_b_f0=keep p020_b_f1=keep p025_b_f0=keep p025_b_f1=keep p030_b_f0=keep p030_b_f1=keep SELECT
- best_single_nmes(top3): p025_b_f1=0.021175, p030_b_f1=0.024780, p025_b_f0=0.026490

### Case 3
- image_path: /mnt/d/yzj/deepseek-r1/finetune/dataset/ibug/helen/trainset/2195220502_1_mirror.jpg
- nme: 0.024725202271288094
- selected_views: p020_b_f0, p020_b_f1, p025_b_f0, p025_b_f1, p030_b_f0, p030_b_f1
- used_views: p020_b_f0, p020_b_f1, p025_b_f0, p025_b_f1, p030_b_f0, p030_b_f1
- parse_source: None
- keep_keys: 
- drop_keys: 
- selector_new_tokens: None
- selector_output: DECIDE: p020_b_f0=keep p020_b_f1=keep p025_b_f0=keep p025_b_f1=keep p030_b_f0=keep p030_b_f1=keep SELECT
- best_single_nmes(top3): p020_b_f1=0.024651, p030_b_f1=0.026098, p025_b_f1=0.035980

### Case 4
- image_path: /mnt/d/yzj/deepseek-r1/finetune/dataset/ibug/afw/5151536225_1.jpg
- nme: 0.027566724346807268
- selected_views: p020_b_f0, p020_b_f1, p025_b_f0, p025_b_f1, p030_b_f0, p030_b_f1
- used_views: p020_b_f0, p020_b_f1, p025_b_f0, p025_b_f1, p030_b_f0, p030_b_f1
- parse_source: None
- keep_keys: 
- drop_keys: 
- selector_new_tokens: None
- selector_output: DECIDE: p020_b_f0=keep p020_b_f1=keep p025_b_f0=keep p025_b_f1=keep p030_b_f0=keep p030_b_f1=keep SELECT
- best_single_nmes(top3): p020_b_f1=0.033506, p025_b_f0=0.036016, p025_b_f1=0.036079

### Case 2
- image_path: /mnt/d/yzj/deepseek-r1/finetune/dataset/ibug/helen/trainset/2167874246_1_mirror.jpg
- nme: 0.03672188120683301
- selected_views: p020_b_f0, p020_b_f1, p025_b_f0, p025_b_f1, p030_b_f0, p030_b_f1
- used_views: p020_b_f0, p020_b_f1, p025_b_f0, p025_b_f1, p030_b_f0, p030_b_f1
- parse_source: None
- keep_keys: 
- drop_keys: 
- selector_new_tokens: None
- selector_output: DECIDE: p020_b_f0=keep p020_b_f1=keep p025_b_f0=keep p025_b_f1=keep p030_b_f0=keep p030_b_f1=keep SELECT
- best_single_nmes(top3): p025_b_f1=0.034372, p020_b_f1=0.035113, p030_b_f1=0.038586

### Case 1
- image_path: /mnt/d/yzj/deepseek-r1/finetune/dataset/ibug/helen/trainset/169346774_2.jpg
- nme: 0.05076408422298292
- selected_views: p020_b_f0, p020_b_f1, p025_b_f0, p025_b_f1, p030_b_f0, p030_b_f1
- used_views: p020_b_f0, p020_b_f1, p025_b_f0, p025_b_f1, p030_b_f0, p030_b_f1
- parse_source: None
- keep_keys: 
- drop_keys: 
- selector_new_tokens: None
- selector_output: DECIDE: p020_b_f0=keep p020_b_f1=keep p025_b_f0=keep p025_b_f1=keep p030_b_f0=keep p030_b_f1=keep SELECT
- best_single_nmes(top3): p025_b_f1=0.050048, p030_b_f1=0.056423, p020_b_f1=0.058260
