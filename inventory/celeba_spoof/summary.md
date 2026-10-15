# CelebA-Spoof inventory

## Data quality

- **train**: n_entries = 494405, label_vs_folder_mismatch = 2022, live_label_with_spoof_type = 0, spoof_label_with_live_type = 0, unknown_spoof_type = 0
- **test**: n_entries = 67170, label_vs_folder_mismatch = 0, live_label_with_spoof_type = 0, spoof_label_with_live_type = 0, unknown_spoof_type = 0

## Images and subjects by group

| official_split   | group      |   n_images |   n_subjects |
|:-----------------|:-----------|-----------:|-------------:|
| test             | live       |      19923 |         1000 |
| test             | mask_3d    |       3610 |          100 |
| test             | paper_mask |      13914 |          353 |
| test             | print      |      15104 |          256 |
| test             | replay     |      14619 |          428 |
| total            | live       |     182385 |         9192 |
| total            | mask_3d    |      44226 |          911 |
| total            | paper_mask |     111013 |         2767 |
| total            | print      |     113648 |         2634 |
| total            | replay     |     110303 |         3722 |
| train            | live       |     162462 |         8192 |
| train            | mask_3d    |      40616 |          811 |
| train            | paper_mask |      97099 |         2415 |
| train            | print      |      98544 |         2378 |
| train            | replay     |      95684 |         3295 |

## Images and subjects by spoof type

| official_split   | spoof_type      |   n_images |   n_subjects |
|:-----------------|:----------------|-----------:|-------------:|
| test             | a4              |       6083 |           92 |
| test             | face_mask       |       4287 |          100 |
| test             | live            |      19923 |         1000 |
| test             | mask_3d         |       3610 |          100 |
| test             | pad             |       3659 |          100 |
| test             | pc              |       6477 |          271 |
| test             | phone           |       4483 |          100 |
| test             | photo           |       3600 |           95 |
| test             | poster          |       5421 |           69 |
| test             | region_mask     |       3530 |          100 |
| test             | upper_body_mask |       6097 |          157 |
| total            | a4              |      37859 |          852 |
| total            | face_mask       |      37934 |          918 |
| total            | live            |     182385 |         9192 |
| total            | mask_3d         |      44226 |          911 |
| total            | pad             |      36744 |          912 |
| total            | pc              |      37549 |         1940 |
| total            | phone           |      36010 |          914 |
| total            | photo           |      39147 |          908 |
| total            | poster          |      36642 |          874 |
| total            | region_mask     |      36815 |          917 |
| total            | upper_body_mask |      36264 |          936 |
| train            | a4              |      31776 |          760 |
| train            | face_mask       |      33647 |          818 |
| train            | live            |     162462 |         8192 |
| train            | mask_3d         |      40616 |          811 |
| train            | pad             |      33085 |          812 |
| train            | pc              |      31072 |         1669 |
| train            | phone           |      31527 |          814 |
| train            | photo           |      35547 |          813 |
| train            | poster          |      31221 |          805 |
| train            | region_mask     |      33285 |          817 |
| train            | upper_body_mask |      30167 |          780 |

## 3D masks

- **train**: 40616 images, 811 subjects; images per subject min/median/max = 29/40/125; subjects that also have live images: 811
- **test**: 3610 images, 100 subjects; images per subject min/median/max = 11/32/266; subjects that also have live images: 100

## Capture conditions of attacks (share within group)

|                       |   mask_3d |   paper_mask |   print |   replay |
|:----------------------|----------:|-------------:|--------:|---------:|
| ('back', 'indoor')    |     0.077 |        0.077 |   0.069 |    0.084 |
| ('back', 'outdoor')   |     0.021 |        0.023 |   0.021 |    0.025 |
| ('dark', 'indoor')    |     0.08  |        0.074 |   0.072 |    0.078 |
| ('dark', 'outdoor')   |     0.024 |        0.021 |   0.021 |    0.029 |
| ('normal', 'indoor')  |     0.442 |        0.477 |   0.497 |    0.474 |
| ('normal', 'outdoor') |     0.157 |        0.141 |   0.123 |    0.125 |
| ('strong', 'indoor')  |     0.145 |        0.14  |   0.154 |    0.145 |
| ('strong', 'outdoor') |     0.053 |        0.047 |   0.043 |    0.04  |
