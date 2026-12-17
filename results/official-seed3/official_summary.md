# RoboDojo Evaluation Summary (Seed 3, Non-Open 34 Tasks)

## Overview (by capability dimension)

Progress marks completion over 34 non-Open tasks × 1 seed (Seed 3; Open 8 tasks excluded per evaluation scope). Cells show `mean ±std` across seeds. Overall Avg SR and Avg Score are the unweighted mean across the 4 evaluated dimensions (Generalization, Precision, Long-Horizon, Memory), matching `scripts/internal/summarize_result.py`.

| Policy | Progress | Generalization SR (%) | Generalization Score | Precision SR (%) | Precision Score | Long-Horizon SR (%) | Long-Horizon Score | Memory SR (%) | Memory Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ActBridge_Agent | 100% | 25.00 ±0.00 | 31.54 ±0.00 | 14.75 ±0.00 | 28.22 ±0.00 | 10.75 ±0.00 | 41.20 ±0.00 | 66.33 ±0.00 | 72.95 ±0.00 | 29.21 ±0.00 | 43.48 ±0.00 |

## Generalization: Standard vs Random (25 episodes each)

| Policy | Standard SR (%) | Standard Score | Random SR (%) | Random Score | Δ SR | Δ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ActBridge_Agent | 27.67 ±0.00 | 34.27 ±0.00 | 22.33 ±0.00 | 28.82 ±0.00 | -5.33 | -5.45 |

### Per-task Standard vs Random

#### ActBridge_Agent

| Task | Seed 3 SR (%) | Seed 3 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: |
| <nobr>stack_bowls</nobr> | 68.00 | 72.80 | 68.00 ±0.00 | 72.80 ±0.00 |
| <nobr>stack_bowls_random</nobr> | 48.00 | 51.60 | 48.00 ±0.00 | 51.60 ±0.00 |
| <nobr>push_T</nobr> | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>push_T_random</nobr> | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>pack_objects_into_box</nobr> | 0.00 | 6.80 | 0.00 ±0.00 | 6.80 ±0.00 |
| <nobr>pack_objects_into_box_random</nobr> | 0.00 | 8.60 | 0.00 ±0.00 | 8.60 ±0.00 |
| <nobr>fold_clothes</nobr> | 0.00 | 18.40 | 0.00 ±0.00 | 18.40 ±0.00 |
| <nobr>fold_clothes_random</nobr> | 0.00 | 19.20 | 0.00 ±0.00 | 19.20 ±0.00 |
| <nobr>hang_mugs</nobr> | 8.00 | 23.20 | 8.00 ±0.00 | 23.20 ±0.00 |
| <nobr>hang_mugs_random</nobr> | 8.00 | 24.20 | 8.00 ±0.00 | 24.20 ±0.00 |
| <nobr>sweep_blocks</nobr> | 4.00 | 4.00 | 4.00 ±0.00 | 4.00 ±0.00 |
| <nobr>sweep_blocks_random</nobr> | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>pour_liquid_into_cup</nobr> | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>pour_liquid_into_cup_random</nobr> | 20.00 | 20.00 | 20.00 ±0.00 | 20.00 ±0.00 |
| <nobr>make_toast</nobr> | 40.00 | 56.00 | 40.00 ±0.00 | 56.00 ±0.00 |
| <nobr>make_toast_random</nobr> | 24.00 | 33.00 | 24.00 ±0.00 | 33.00 ±0.00 |
| <nobr>arrange_largest_number</nobr> | 76.00 | 82.60 | 76.00 ±0.00 | 82.60 ±0.00 |
| <nobr>arrange_largest_number_random</nobr> | 60.00 | 69.80 | 60.00 ±0.00 | 69.80 ±0.00 |
| <nobr>sort_nesting_dolls_by_size</nobr> | 44.00 | 44.00 | 44.00 ±0.00 | 44.00 ±0.00 |
| <nobr>sort_nesting_dolls_by_size_random</nobr> | 20.00 | 20.00 | 20.00 ±0.00 | 20.00 ±0.00 |
| <nobr>store_laptop_and_headphones</nobr> | 4.00 | 13.60 | 4.00 ±0.00 | 13.60 ±0.00 |
| <nobr>store_laptop_and_headphones_random</nobr> | 0.00 | 9.60 | 0.00 ±0.00 | 9.60 ±0.00 |
| <nobr>stack_blocks</nobr> | 88.00 | 89.80 | 88.00 ±0.00 | 89.80 ±0.00 |
| <nobr>stack_blocks_random</nobr> | 88.00 | 89.80 | 88.00 ±0.00 | 89.80 ±0.00 |
| **Avg Standard** | 27.67 | 34.27 | 27.67 ±0.00 | 34.27 ±0.00 |
| **Avg Random** | 22.33 | 28.82 | 22.33 ±0.00 | 28.82 ±0.00 |

## ActBridge_Agent

| Task | Dimension | Seed 3 SR (%) | Seed 3 Score | Avg SR (%) | Avg Score |
| --- | --- | ---: | ---: | ---: | ---: |
| <nobr>arrange_largest_number</nobr> | Generalization | 68.00 | 76.20 | 68.00 ±0.00 | 76.20 ±0.00 |
| <nobr>build_tower</nobr> | Precision | 0.00 | 17.60 | 0.00 ±0.00 | 17.60 ±0.00 |
| <nobr>classify_objects</nobr> | Long-Horizon | 58.00 | 73.30 | 58.00 ±0.00 | 73.30 ±0.00 |
| <nobr>cover_blocks</nobr> | Memory | 86.00 | 90.20 | 86.00 ±0.00 | 90.20 ±0.00 |
| <nobr>deposit_coin</nobr> | Precision | 30.00 | 42.80 | 30.00 ±0.00 | 42.80 ±0.00 |
| <nobr>fasten_screws</nobr> | Precision | 18.00 | 45.20 | 18.00 ±0.00 | 45.20 ±0.00 |
| <nobr>fill_egg_holder</nobr> | Long-Horizon | 0.00 | 8.20 | 0.00 ±0.00 | 8.20 ±0.00 |
| <nobr>fill_pen_holder</nobr> | Long-Horizon | 4.00 | 37.50 | 4.00 ±0.00 | 37.50 ±0.00 |
| <nobr>fold_clothes</nobr> | Generalization | 0.00 | 18.80 | 0.00 ±0.00 | 18.80 ±0.00 |
| <nobr>hang_mugs</nobr> | Generalization | 8.00 | 23.70 | 8.00 ±0.00 | 23.70 ±0.00 |
| <nobr>imitate_sorting_sequence</nobr> | Memory | 0.00 | 35.50 | 0.00 ±0.00 | 35.50 ±0.00 |
| <nobr>insert_key</nobr> | Precision | 0.00 | 15.00 | 0.00 ±0.00 | 15.00 ±0.00 |
| <nobr>insert_tubes</nobr> | Precision | 6.00 | 41.20 | 6.00 ±0.00 | 41.20 ±0.00 |
| <nobr>make_kong</nobr> | Long-Horizon | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>make_toast</nobr> | Generalization | 32.00 | 44.50 | 32.00 ±0.00 | 44.50 ±0.00 |
| <nobr>match_and_pick_from_conveyor</nobr> | Memory | 94.00 | 94.00 | 94.00 ±0.00 | 94.00 ±0.00 |
| <nobr>organize_table</nobr> | Long-Horizon | 18.00 | 64.50 | 18.00 ±0.00 | 64.50 ±0.00 |
| <nobr>pack_objects_into_box</nobr> | Generalization | 0.00 | 7.70 | 0.00 ±0.00 | 7.70 ±0.00 |
| <nobr>play_Xylophone</nobr> | Precision | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>play_stacking_toy</nobr> | Long-Horizon | 0.00 | 41.40 | 0.00 ±0.00 | 41.40 ±0.00 |
| <nobr>play_tic_tac_toe</nobr> | Long-Horizon | 2.00 | 69.50 | 2.00 ±0.00 | 69.50 ±0.00 |
| <nobr>plug_in_charger</nobr> | Precision | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>pour_balls_into_vase</nobr> | Precision | 64.00 | 64.00 | 64.00 ±0.00 | 64.00 ±0.00 |
| <nobr>pour_liquid_into_cup</nobr> | Generalization | 10.00 | 10.00 | 10.00 ±0.00 | 10.00 ±0.00 |
| <nobr>press_by_number</nobr> | Memory | 68.00 | 68.00 | 68.00 ±0.00 | 68.00 ±0.00 |
| <nobr>push_T</nobr> | Generalization | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>put_bottles_into_dustbin</nobr> | Long-Horizon | 4.00 | 35.20 | 4.00 ±0.00 | 35.20 ±0.00 |
| <nobr>sort_nesting_dolls_by_size</nobr> | Generalization | 32.00 | 32.00 | 32.00 ±0.00 | 32.00 ±0.00 |
| <nobr>stack_blocks</nobr> | Generalization | 88.00 | 89.80 | 88.00 ±0.00 | 89.80 ±0.00 |
| <nobr>stack_bowls</nobr> | Generalization | 58.00 | 62.20 | 58.00 ±0.00 | 62.20 ±0.00 |
| <nobr>store_laptop_and_headphones</nobr> | Generalization | 2.00 | 11.60 | 2.00 ±0.00 | 11.60 ±0.00 |
| <nobr>swap_T</nobr> | Memory | 58.00 | 58.00 | 58.00 ±0.00 | 58.00 ±0.00 |
| <nobr>swap_blocks</nobr> | Memory | 92.00 | 92.00 | 92.00 ±0.00 | 92.00 ±0.00 |
| <nobr>sweep_blocks</nobr> | Generalization | 2.00 | 2.00 | 2.00 ±0.00 | 2.00 ±0.00 |
| **Avg (34 tasks equal weight)** | - | 26.53 | 40.34 | 26.53 ±0.00 | 40.34 ±0.00 |
| **Avg (4 dims equal weight, official)** | - | 29.21 | 43.48 | 29.21 ±0.00 | 43.48 ±0.00 |
