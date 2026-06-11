# Diagnosis Sparse Check

- run: `selector_diagrules_sparsecheck_eval1_20260427_224049`
- nme: `0.056952647310234215`
- selected_views: `['p025_b_f0', 'p025_b_f1', 'p030_b_f0', 'p020_b_f1']`
- aggregate_choice: `median_nearest_half_hybrid+blend_smooth_jawbrow`

![sample](./images/169346774_2.jpg)

## Diagnosis

```json
{
  "pose": "left_yaw",
  "crop_status": "tight",
  "boundary_risk": "medium",
  "symmetry_risk": "low",
  "hard_regions": [
    "mouth",
    "eyes"
  ],
  "recommended_thoughts": [
    "shift_probe",
    "upper_face_probe"
  ]
}
```

## Raw Output

```text
{
  "pose": "left_yaw",
  "crop_status": "tight",
  "boundary_risk": "medium",
  "symmetry_risk": "low",
  "hard_regions": ["mouth","eyes"],
  "recommended_thoughts": ["shift_probe","upper_face_probe"]
}
```