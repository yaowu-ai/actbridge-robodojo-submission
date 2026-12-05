# RoboDojo Evaluation Summary

## Overview (by capability dimension)

Progress † marks incomplete evaluation (126 = 42 tasks × 3 seeds). Cells show `mean ±std` across seeds; scores reflect completed cells only. Policies are sorted by overall Avg SR.

| Policy | Progress | Generalization SR (%) | Generalization Score | Precision SR (%) | Precision Score | Long-Horizon SR (%) | Long-Horizon Score | Memory SR (%) | Memory Score | Open SR (%) | Open Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ActBridgeCode_gpt_6_2_sol | 27.0% † (34/126) | 43.50 ±0.00 | 49.62 ±0.00 | 42.25 ±0.00 | 49.52 ±0.00 | 49.00 ±0.00 | 63.58 ±0.00 | 90.33 ±0.00 | 90.43 ±0.00 |  |  | 56.27 ±0.00 | 63.29 ±0.00 |

## Generalization: Standard vs Random (25 episodes each)

Each cell shows `mean ±std` across seeds, averaged over the 12 Generalization tasks with completed data for that half. Δ = Random − Standard (mean SR). Sorted by Standard SR.

| Policy | Standard SR (%) | Standard Score | Random SR (%) | Random Score | Δ SR | Δ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ActBridgeCode_gpt_6_2_sol | 45.00 ±0.00 | 52.03 ±0.00 | 42.00 ±0.00 | 47.20 ±0.00 | -3.00 | -4.83 |

### Per-task Standard vs Random

Additional view only: each of the 12 Generalization tasks is listed as the 25-episode standard split and its `_random` sibling. Columns match the per-policy all-task tables. Existing merged 50-episode scores are unchanged.

#### ActBridgeCode_gpt_6_2_sol

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>stack_bowls</nobr> | 96 | 96.60 |  |  |  |  |  |  |
| <nobr>stack_bowls_random</nobr> | 88 | 89.80 |  |  |  |  |  |  |
| <nobr>push_T</nobr> | 52 | 52.00 |  |  |  |  |  |  |
| <nobr>push_T_random</nobr> | 48 | 48.00 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box</nobr> | 0 | 11.80 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box_random</nobr> | 0 | 10.00 |  |  |  |  |  |  |
| <nobr>fold_clothes</nobr> | 24 | 39.20 |  |  |  |  |  |  |
| <nobr>fold_clothes_random</nobr> | 52 | 61.60 |  |  |  |  |  |  |
| <nobr>hang_mugs</nobr> | 8 | 32.20 |  |  |  |  |  |  |
| <nobr>hang_mugs_random</nobr> | 8 | 28.20 |  |  |  |  |  |  |
| <nobr>sweep_blocks</nobr> | 84 | 84.00 |  |  |  |  |  |  |
| <nobr>sweep_blocks_random</nobr> | 52 | 52.00 |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup</nobr> | 24 | 24.00 |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup_random</nobr> | 24 | 24.00 |  |  |  |  |  |  |
| <nobr>make_toast</nobr> | 20 | 31.00 |  |  |  |  |  |  |
| <nobr>make_toast_random</nobr> | 12 | 16.00 |  |  |  |  |  |  |
| <nobr>arrange_largest_number</nobr> | 72 | 82.40 |  |  |  |  |  |  |
| <nobr>arrange_largest_number_random</nobr> | 76 | 80.80 |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size</nobr> | 60 | 60.00 |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size_random</nobr> | 44 | 44.00 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones</nobr> | 0 | 11.20 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones_random</nobr> | 0 | 12.00 |  |  |  |  |  |  |
| <nobr>stack_blocks</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>stack_blocks_random</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| **Avg Standard** | 45.0 | 52.03 |  |  |  |  | 45 ±0 | 52.03 ±0.00 |
| **Avg Random** | 42.0 | 47.20 |  |  |  |  | 42 ±0 | 47.20 ±0.00 |

## ActBridgeCode_gpt_6_2_sol

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>align_blocks</nobr> |  |  |  |  |  |  |  |  |
| <nobr>arrange_largest_number</nobr> | 74 | 81.60 |  |  |  |  |  |  |
| <nobr>build_tower</nobr> | 44 | 52.20 |  |  |  |  |  |  |
| <nobr>classify_objects</nobr> | 98 | 98.80 |  |  |  |  |  |  |
| <nobr>classify_objects_by_language</nobr> |  |  |  |  |  |  |  |  |
| <nobr>cover_blocks</nobr> | 98 | 98.60 |  |  |  |  |  |  |
| <nobr>deposit_coin</nobr> | 40 | 45.60 |  |  |  |  |  |  |
| <nobr>fasten_screws</nobr> | 76 | 86.20 |  |  |  |  |  |  |
| <nobr>fill_egg_holder</nobr> | 0 | 22.10 |  |  |  |  |  |  |
| <nobr>fill_pen_holder</nobr> | 2 | 30.00 |  |  |  |  |  |  |
| <nobr>fold_clothes</nobr> | 38 | 50.40 |  |  |  |  |  |  |
| <nobr>general_pickup</nobr> |  |  |  |  |  |  |  |  |
| <nobr>hang_mugs</nobr> | 8 | 30.20 |  |  |  |  |  |  |
| <nobr>imitate_sorting_sequence</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>insert_key</nobr> | 0 | 15.00 |  |  |  |  |  |  |
| <nobr>insert_tubes</nobr> | 20 | 39.20 |  |  |  |  |  |  |
| <nobr>make_kong</nobr> | 6 | 6.00 |  |  |  |  |  |  |
| <nobr>make_toast</nobr> | 16 | 23.50 |  |  |  |  |  |  |
| <nobr>match_and_pick_from_conveyor</nobr> | 90 | 90.00 |  |  |  |  |  |  |
| <nobr>organize_table</nobr> | 26 | 70.50 |  |  |  |  |  |  |
| <nobr>pack_objects_into_box</nobr> | 0 | 10.90 |  |  |  |  |  |  |
| <nobr>pick_from_conveyor_by_image</nobr> |  |  |  |  |  |  |  |  |
| <nobr>play_Xylophone</nobr> | 82 | 82.00 |  |  |  |  |  |  |
| <nobr>play_stacking_toy</nobr> | 94 | 97.00 |  |  |  |  |  |  |
| <nobr>play_tic_tac_toe</nobr> | 76 | 90.20 |  |  |  |  |  |  |
| <nobr>plug_in_charger</nobr> | 24 | 24.00 |  |  |  |  |  |  |
| <nobr>pour_balls_into_vase</nobr> | 52 | 52.00 |  |  |  |  |  |  |
| <nobr>pour_by_language</nobr> |  |  |  |  |  |  |  |  |
| <nobr>pour_liquid_into_cup</nobr> | 24 | 24.00 |  |  |  |  |  |  |
| <nobr>press_by_number</nobr> | 54 | 54.00 |  |  |  |  |  |  |
| <nobr>push_T</nobr> | 50 | 50.00 |  |  |  |  |  |  |
| <nobr>put_bottles_into_dustbin</nobr> | 90 | 94.00 |  |  |  |  |  |  |
| <nobr>solve_equation</nobr> |  |  |  |  |  |  |  |  |
| <nobr>sort_nesting_dolls_by_size</nobr> | 52 | 52.00 |  |  |  |  |  |  |
| <nobr>stack_blocks</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>stack_blocks_by_language</nobr> |  |  |  |  |  |  |  |  |
| <nobr>stack_bowls</nobr> | 92 | 93.20 |  |  |  |  |  |  |
| <nobr>store_laptop_and_headphones</nobr> | 0 | 11.60 |  |  |  |  |  |  |
| <nobr>store_tools_in_toolbox</nobr> |  |  |  |  |  |  |  |  |
| <nobr>swap_T</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>swap_blocks</nobr> | 100 | 100.00 |  |  |  |  |  |  |
| <nobr>sweep_blocks</nobr> | 68 | 68.00 |  |  |  |  |  |  |
| **Avg (per seed)** | 52.8 | 60.08 |  |  |  |  | 53 ±0 | 60.08 ±0.00 |

