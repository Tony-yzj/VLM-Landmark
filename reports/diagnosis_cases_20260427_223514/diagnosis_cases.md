# Diagnosis Cases

- source_run: `selector_diagrules_template_eval2_20260427_220502`
- source_summary: `train/thinking-test/runs/selector_diagrules_template_eval2_20260427_220502/summary.json`
- policy_mode: `diagnosis_rules`
- mean_nme: `0.04489206656578283`
- valid_nme_samples: `2/2`

## case_01

![case_01](./images/case_01_169346774_2.jpg)

- status: `ok`
- nme: `0.050782927490942466`
- diagnosis: `{"pose": "left_yaw", "crop_status": "tight", "boundary_risk": "medium", "symmetry_risk": "medium", "hard_regions": ["jaw", "brow", "eyes", "nose", "mouth"], "recommended_thoughts": ["context_expansion", "symmetry_check", "scale_probe", "shift_probe", "upper_face_probe", "lower_face_probe"]}`
- core_views: `['p025_b_f0', 'p025_b_f1', 'p030_b_f0']`
- extra_used: `['p020_b_f0', 'p020_b_f1', 'p030_b_f1']`
- selected_views: `['p025_b_f0', 'p025_b_f1', 'p030_b_f0', 'p020_b_f0', 'p020_b_f1', 'p030_b_f1']`
- aggregate_choice: `median_nearest_half_hybrid+blend_smooth_jawbrow`

## case_02

![case_02](./images/case_02_2167874246_1_mirror.jpg)

- status: `ok`
- nme: `0.039001205640623204`
- diagnosis: `{"pose": "left_yaw", "crop_status": "tight", "boundary_risk": "medium", "symmetry_risk": "medium", "hard_regions": ["jaw", "brow", "eyes", "nose", "mouth"], "recommended_thoughts": ["context_expansion", "symmetry_check", "scale_probe", "shift_probe", "upper_face_probe", "lower_face_probe"]}`
- core_views: `['p025_b_f0', 'p025_b_f1', 'p030_b_f0']`
- extra_used: `['p020_b_f0', 'p020_b_f1', 'p030_b_f1']`
- selected_views: `['p025_b_f0', 'p025_b_f1', 'p030_b_f0', 'p020_b_f0', 'p020_b_f1', 'p030_b_f1']`
- aggregate_choice: `median_nearest_half_hybrid+blend_smooth_jawbrow`
