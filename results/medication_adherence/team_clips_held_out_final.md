# Team clips: false-Taken check (held_out_final, 2026-11-29 02:40:40)

**Real people, NO medication events.** Every Taken here is a false Taken; this measures false Taken only, never recall. Dose windows, medicine spots and dose forms are made up (`configs/adherence_team_clips.yaml`).

- Split: **held_out**; clips 33, windows 396 (3 spots x 4 dose forms per clip)
- Settings changed from configs/adherence.yaml: none
- **False Taken: 0 / 396 windows = 0.0% (95% CI 0.0%-0.0%, cluster bootstrap over clips; Wilson per window 0.0%-1.0%)**
- Clips with any false Taken: 0 / 33 = 0.0% (Wilson 0.0%-10.4%)
- Fall clips that produced a Taken: **0** 
- Runtime: pose 18.6 s per clip on average (0.89 s per second of video, 10 Hz, CPU; cached after the first run); rules 572 ms per clip for all 12 windows

| Category | Clips | Windows | False Taken | Rate (95% CI) | Unconfirmed | Unknown | Missed |
|---|---|---|---|---|---|---|---|
| bending | 1 | 12 | 0 | 0.0% (0.0%-0.0%) | 33.3% | 0.0% | 66.7% |
| fall | 6 | 72 | 0 | 0.0% (0.0%-0.0%) | 33.3% | 0.0% | 66.7% |
| lying | 17 | 204 | 0 | 0.0% (0.0%-0.0%) | 21.6% | 21.6% | 56.9% |
| occluded | 2 | 24 | 0 | 0.0% (0.0%-0.0%) | 66.7% | 16.7% | 16.7% |
| sitting | 3 | 36 | 0 | 0.0% (0.0%-0.0%) | 44.4% | 0.0% | 55.6% |
| walking_standing | 4 | 48 | 0 | 0.0% (0.0%-0.0%) | 58.3% | 0.0% | 41.7% |
| **all** | 33 | 396 | 0 | 0.0% (0.0%-0.0%) | 33.3% | 12.1% | 54.5% |

| Dose form | Windows | False Taken | Rate (95% CI) | Unconfirmed |
|---|---|---|---|---|
| cup | 99 | 0 | 0.0% (0.0%-0.0%) | 33.3% |
| direct | 99 | 0 | 0.0% (0.0%-0.0%) | 33.3% |
| oral | 99 | 0 | 0.0% (0.0%-0.0%) | 33.3% |
| spoon | 99 | 0 | 0.0% (0.0%-0.0%) | 33.3% |

## Every Taken (all false)

None.

## Unconfirmed windows: what started them

Unconfirmed means a medicine-spot touch was seen but the sequence did not complete; these go to the VLM / caregiver. Count by category and spot:

- bending / table_centre: 4
- fall / table_centre: 16
- fall / table_left: 8
- lying / table_centre: 32
- lying / table_right: 12
- occluded / table_centre: 8
- occluded / table_right: 8
- sitting / table_centre: 12
- sitting / table_right: 4
- walking_standing / table_centre: 16
- walking_standing / table_left: 8
- walking_standing / table_right: 4
