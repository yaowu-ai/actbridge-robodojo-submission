# RoboDojo Evaluation Summary

## Overview (by capability dimension)

Progress † marks incomplete evaluation (126 = 42 tasks × 3 seeds). Cells show `mean ±std` across seeds; scores reflect completed cells only. Policies are sorted by overall Avg SR.

| Policy | Progress | Generalization SR (%) | Generalization Score | Precision SR (%) | Precision Score | Long-Horizon SR (%) | Long-Horizon Score | Memory SR (%) | Memory Score | Open SR (%) | Open Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ActBridge_Agent (arx_x5) | 27.0% † (34/126) | 24.67 ±0.00 | 31.73 ±0.00 | 11.50 ±0.00 | 24.34 ±0.00 | 7.75 ±0.00 | 38.52 ±0.00 | 63.33 ±0.00 | 69.30 ±0.00 |  |  | 26.81 ±0.00 | 40.97 ±0.00 |

## Generalization: Standard vs Random (25 episodes each)

Each cell shows `mean ±std` across seeds, averaged over the 12 Generalization tasks with completed data for that half. Δ = Random − Standard (mean SR). Sorted by Standard SR.

| Policy | Standard SR (%) | Standard Score | Random SR (%) | Random Score | Δ SR | Δ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ActBridge_Agent (arx_x5) | 27.33 ±0.00 | 33.65 ±0.00 | 22.00 ±0.00 | 29.82 ±0.00 | -5.33 | -3.83 |

### Per-task Standard vs Random

Additional view only: each of the 12 Generalization tasks is listed as the 25-episode standard split and its `_random` sibling. Columns match the per-policy all-task tables. Existing merged 50-episode scores are unchanged.

#### ActBridge_Agent (arx_x5)

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>stack_bowls</nobr> | 60 | 63.60 |  |  |  |  |  |  |
| <nobr>stack_bowls_random</nobr> | 64 | 69.40 |  |  |  |  |  |  |
| <nobr>push_T</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>push_T_random</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box</nobr> | 0 | 7.40 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box_random</nobr> | 0 | 7.40 |  |  |  |  |  |  |
| <nobr>fold_clothes</nobr> | 0 | 18.40 |  |  |  |  |  |  |
| <nobr>fold_clothes_random</nobr> | 0 | 19.20 |  |  |  |  |  |  |
| <nobr>hang_mugs</nobr> | 12 | 32.40 |  |  |  |  |  |  |
| <nobr>hang_mugs_random</nobr> | 8 | 28.80 |  |  |  |  |  |  |
| <nobr>sweep_blocks</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>sweep_blocks_random</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup_random</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>make_toast</nobr> | 40 | 48.00 |  |  |  |  |  |  |
| <nobr>make_toast_random</nobr> | 16 | 36.00 |  |  |  |  |  |  |
| <nobr>arrange_largest_number</nobr> | 76 | 85.20 |  |  |  |  |  |  |
| <nobr>arrange_largest_number_random</nobr> | 60 | 69.40 |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size</nobr> | 40 | 40.00 |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size_random</nobr> | 24 | 24.00 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones</nobr> | 0 | 8.80 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones_random</nobr> | 0 | 10.40 |  |  |  |  |  |  |
| <nobr>stack_blocks</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>stack_blocks_random</nobr> | 92 | 93.20 |  |  |  |  |  |  |
| **Avg Standard** | 27.3 | 33.65 |  |  |  |  | 27 ±0 | 33.65 ±0.00 |
| **Avg Random** | 22.0 | 29.82 |  |  |  |  | 22 ±0 | 29.82 ±0.00 |

## ActBridge_Agent (arx_x5)

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>align_blocks</nobr> |  |  |  |  |  |  |  |  |
| <nobr>arrange_largest_number</nobr> | 68 | 77.30 |  |  |  |  |  |  |
| <nobr>build_tower</nobr> | 0 | 17.60 |  |  |  |  |  |  |
| <nobr>classify_objects</nobr> | 40 | 63.00 |  |  |  |  |  |  |
| <nobr>classify_objects_by_language</nobr> |  |  |  |  |  |  |  |  |
| <nobr>cover_blocks</nobr> | 88 | 91.60 |  |  |  |  |  |  |
| <nobr>deposit_coin</nobr> | 50 | 58.40 |  |  |  |  |  |  |
| <nobr>fasten_screws</nobr> | 16 | 44.00 |  |  |  |  |  |  |
| <nobr>fill_egg_holder</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>fill_pen_holder</nobr> | 2 | 36.00 |  |  |  |  |  |  |
| <nobr>fold_clothes</nobr> | 0 | 18.80 |  |  |  |  |  |  |
| <nobr>general_pickup</nobr> |  |  |  |  |  |  |  |  |
| <nobr>hang_mugs</nobr> | 10 | 30.60 |  |  |  |  |  |  |
| <nobr>imitate_sorting_sequence</nobr> | 24 | 56.20 |  |  |  |  |  |  |
| <nobr>insert_key</nobr> | 2 | 16.70 |  |  |  |  |  |  |
| <nobr>insert_tubes</nobr> | 6 | 40.00 |  |  |  |  |  |  |
| <nobr>make_kong</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>make_toast</nobr> | 28 | 42.00 |  |  |  |  |  |  |
| <nobr>match_and_pick_from_conveyor</nobr> | 92 | 92.00 |  |  |  |  |  |  |
| <nobr>organize_table</nobr> | 16 | 64.00 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box</nobr> | 0 | 7.40 |  |  |  |  |  |  |
| <nobr>pick_from_conveyor_by_image</nobr> |  |  |  |  |  |  |  |  |
| <nobr>play_Xylophone</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>play_stacking_toy</nobr> | 0 | 40.40 |  |  |  |  |  |  |
| <nobr>play_tic_tac_toe</nobr> | 2 | 70.20 |  |  |  |  |  |  |
| <nobr>plug_in_charger</nobr> | 2 | 2.00 |  |  |  |  |  |  |
| <nobr>pour_balls_into_vase</nobr> | 16 | 16.00 |  |  |  |  |  |  |
| <nobr>pour_by_language</nobr> |  |  |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>press_by_number</nobr> | 48 | 48.00 |  |  |  |  |  |  |
| <nobr>push_T</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| <nobr>put_bottles_into_dustbin</nobr> | 2 | 34.60 |  |  |  |  |  |  |
| <nobr>solve_equation</nobr> |  |  |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size</nobr> | 32 | 32.00 |  |  |  |  |  |  |
| <nobr>stack_blocks</nobr> | 96 | 96.60 |  |  |  |  |  |  |
| <nobr>stack_blocks_by_language</nobr> |  |  |  |  |  |  |  |  |
| <nobr>stack_bowls</nobr> | 62 | 66.50 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones</nobr> | 0 | 9.60 |  |  |  |  |  |  |
| <nobr>store_tools_in_toolbox</nobr> |  |  |  |  |  |  |  |  |
| <nobr>swap_T</nobr> | 50 | 50.00 |  |  |  |  |  |  |
| <nobr>swap_blocks</nobr> | 78 | 78.00 |  |  |  |  |  |  |
| <nobr>sweep_blocks</nobr> | 0 | 0.00 |  |  |  |  |  |  |
| **Avg (per seed)** | 24.4 | 38.22 |  |  |  |  | 24 ±0 | 38.22 ±0.00 |

