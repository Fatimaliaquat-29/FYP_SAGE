# Team clips: false-Taken check (dev_tilt60, 2026-11-29 02:26:50)

**Real people, NO medication events.** Every Taken here is a false Taken; this measures false Taken only, never recall. Dose windows, medicine spots and dose forms are made up (`configs/adherence_team_clips.yaml`).

- Split: **dev**; clips 83, windows 996 (3 spots x 4 dose forms per clip)
- Settings changed from configs/adherence.yaml: {'contact.max_torso_tilt_deg': 60}
- **False Taken: 2 / 996 windows = 0.2% (95% CI 0.0%-0.5%, cluster bootstrap over clips; Wilson per window 0.1%-0.7%)**
- Clips with any false Taken: 2 / 83 = 2.4% (Wilson 0.7%-8.4%)
- Fall clips that produced a Taken: **1** ['Testing/Sanawar Testing 7-25-26/Fall_and_lie.mp4']
- Runtime: pose 10.4 s per clip on average (0.95 s per second of video, 10 Hz, CPU; cached after the first run); rules 180 ms per clip for all 12 windows

| Category | Clips | Windows | False Taken | Rate (95% CI) | Unconfirmed | Unknown | Missed |
|---|---|---|---|---|---|---|---|
| bending | 13 | 156 | 1 | 0.6% (0.0%-1.9%) | 27.6% | 0.0% | 71.8% |
| fall | 20 | 240 | 1 | 0.4% (0.0%-1.2%) | 39.6% | 5.0% | 55.0% |
| lying | 12 | 144 | 0 | 0.0% (0.0%-0.0%) | 8.3% | 0.0% | 91.7% |
| sitting | 22 | 264 | 0 | 0.0% (0.0%-0.0%) | 19.7% | 4.5% | 75.8% |
| walking_standing | 16 | 192 | 0 | 0.0% (0.0%-0.0%) | 37.5% | 6.2% | 56.2% |
| **all** | 83 | 996 | 2 | 0.2% (0.0%-0.5%) | 27.5% | 3.6% | 68.7% |

| Dose form | Windows | False Taken | Rate (95% CI) | Unconfirmed |
|---|---|---|---|---|
| cup | 249 | 0 | 0.0% (0.0%-0.0%) | 27.7% |
| direct | 249 | 2 | 0.8% (0.0%-2.0%) | 26.9% |
| oral | 249 | 0 | 0.0% (0.0%-0.0%) | 27.7% |
| spoon | 249 | 0 | 0.0% (0.0%-0.0%) | 27.7% |

## Every Taken (all false)

| Clip | Category | Spot | Form | Outcome | Cues that fired | Reason |
|---|---|---|---|---|---|---|
| Testing/Sanawar Testing 7-25-26/Fall_and_lie.mp4 | fall | table_centre | direct | TAKEN | touch@0.3s, mouth(short)@7.4-7.6s | sequence complete |
| test_footage/GAIT_Analysis_Test_Footages/Deep_Bend.mov | bending | table_centre | direct | TAKEN | touch@0.0s, mouth(short)@8.2-8.3s, mouth(short)@8.5-9.6s | sequence complete |

## Unconfirmed windows: what started them

Unconfirmed means a medicine-spot touch was seen but the sequence did not complete; these go to the VLM / caregiver. Count by category and spot:

- bending / table_centre: 35
- bending / table_left: 8
- fall / table_centre: 63
- fall / table_left: 24
- fall / table_right: 8
- lying / table_centre: 4
- lying / table_left: 8
- sitting / table_centre: 32
- sitting / table_left: 20
- walking_standing / table_centre: 36
- walking_standing / table_left: 36
