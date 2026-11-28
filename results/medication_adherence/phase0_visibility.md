# Phase 0: pose visibility on existing team clips (gate G4)

**Provisional.** These clips were not filmed from a high corner and nobody takes pills in them. Shrinking the frame simulates a farther person, not the downward viewing angle. Re-run this on the Phase 1 pilot footage before trusting it.

A frame is *usable* when a hand point (wrist or index finger) and a mouth point (mouth corner or nose) both have visibility >= 0.5. Shares are over frames where MediaPipe found a person.

## Gate

- Median usable share, native resolution: **100%** (needs >= 80%)
- Median usable share, simulated 4 m: **100%** (needs >= 70%)
- Clips counted: 31 (clips with an unverified rotation are left out)
- Result: **PASS** -> fallback (cup/container box next to the face + VLM) stays off

## Pixel budget for a 4 cm pill bottle (assumed 69 degree lens)

| Frame width | Distance | Bottle width in the frame | If the whole frame is shrunk to 640 |
|---|---|---|---|
| 1920 px | 3 m | 19 px | 6 px |
| 1920 px | 4 m | 14 px | 5 px |
| 1920 px | 5 m | 11 px | 4 px |
| 1280 px | 3 m | 12 px | 6 px |
| 1280 px | 4 m | 9 px | 5 px |
| 1280 px | 5 m | 7 px | 4 px |

## Per clip

| Clip | Cam height | Est. distance | Person found | Usable native | Usable 3 m | Usable 4 m | Usable 5 m | Wrist native | Mouth native | Mouth width px | Bottle px here |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Testing/Hussain Testing 7-23-26/normal.mp4 | unknown | 5.0 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 6 | 5 |
| Testing/Hussain Testing 7-23-26/old.mp4 | unknown | 3.7 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 7 | 7 |
| Testing/Hussain Testing 7-30-26/Bend_pickup_lowLight.MOV (rotation unverified) | unknown | 3.4 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 11 | 11 |
| Testing/Hussain Testing 7-30-26/Bend_pickup_lowLight_leftRight.MOV (rotation unverified) | unknown | 5.3 m | 89% | 100% | 100% | 100% | 100% | 100% | 100% | 5 | 7 |
| Testing/Hussain Testing 7-30-26/Bend_pickup_normalLight.MOV (rotation unverified) | unknown | 3.3 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 10 | 11 |
| Testing/Hussain Testing 7-30-26/Bend_pickup_normalLight_back.MOV (rotation unverified) | unknown | 3.5 m | 100% | 76% | 76% | 83% | 86% | 76% | 100% | 9 | 10 |
| Testing/Hussain Testing 7-30-26/Bend_pickup_normalLight_leftRight.MOV (rotation unverified) | unknown | 4.5 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 7 | 8 |
| Testing/Hussain Testing 7-30-26/Bend_pickup_squat_lowLight.MOV (rotation unverified) | unknown | 3.2 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 15 | 12 |
| Testing/Hussain Testing 7-30-26/Bend_pickup_squat_normalLight.MOV (rotation unverified) | unknown | 3.2 m | 91% | 100% | 100% | 100% | 100% | 100% | 100% | 10 | 12 |
| Testing/Hussain Testing 7-30-26/Kneeling.MOV (rotation unverified) | unknown | 9.5 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 4 | 4 |
| Testing/Hussain Testing 7-30-26/LyingdownSlowly.MOV (rotation unverified) | unknown | 4.5 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 7 | 8 |
| Testing/Hussain Testing 7-30-26/Moving_in_out_frame.MOV (rotation unverified) | unknown | 3.1 m | 86% | 100% | 100% | 100% | 100% | 100% | 100% | 12 | 12 |
| Testing/Hussain Testing 7-30-26/Moving_in_out_frame_withFall.MOV (rotation unverified) | unknown | 9.5 m | 53% | 100% | 100% | 88% | 86% | 100% | 100% | 6 | 4 |
| Testing/Hussain Testing 7-30-26/Sit_Stand_AnklesInvisible.MOV (rotation unverified) | unknown | 3.6 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 13 | 10 |
| Testing/Hussain Testing 7-30-26/SitFast_GetupFast.MOV (rotation unverified) | unknown | 3.6 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 13 | 10 |
| Testing/Hussain Testing 7-30-26/SitFloor_crossedLegs.MOV (rotation unverified) | unknown | 4.6 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 8 | 8 |
| Testing/Hussain Testing 7-30-26/SitFloor_lowKeypoints.MOV (rotation unverified) | unknown | 4.3 m | 95% | 100% | 100% | 100% | 100% | 100% | 100% | 11 | 9 |
| Testing/Hussain Testing 7-30-26/SitFloor_lowKeypoints_crossedLegs.MOV (rotation unverified) | unknown | 4.2 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 8 | 9 |
| Testing/Hussain Testing 7-30-26/Sitting_HalfLandmarks.MOV (rotation unverified) | unknown | 2.6 m | 67% | 100% | 100% | 80% | 100% | 100% | 100% | 17 | 14 |
| Testing/Hussain Testing 7-30-26/Sitting_Lying_FewLandmarks.MOV (rotation unverified) | unknown | 2.5 m | 96% | 100% | 100% | 100% | 100% | 100% | 100% | 18 | 15 |
| Testing/Hussain Testing 7-30-26/Sitting_Lying_FewLandmarks_back.MOV (rotation unverified) | unknown | 3.0 m | 97% | 75% | 61% | 58% | 55% | 75% | 100% | 15 | 12 |
| Testing/Hussain Testing 8-2-26/Fall_backward_2.MOV (rotation unverified) | unknown | 3.9 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 17 | 15 |
| Testing/Hussain Testing 8-2-26/Fall_backward_3.MOV (rotation unverified) | unknown | 4.3 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 23 | 13 |
| Testing/Hussain Testing 8-2-26/Fall_backward_4.MOV (rotation unverified) | unknown | 4.7 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 18 | 12 |
| Testing/Hussain Testing 8-2-26/Fall_forward_2.MOV (rotation unverified) | unknown | 3.8 m | 89% | 100% | 100% | 100% | 100% | 100% | 100% | 9 | 15 |
| Testing/Hussain Testing 8-2-26/Fall_from_chair_2.MOV (rotation unverified) | unknown | 3.3 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 14 | 17 |
| Testing/Hussain Testing 8-2-26/Fall_slow_collapse.MOV (rotation unverified) | unknown | 3.3 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 25 | 17 |
| Testing/Sanawar Testing 7-22-26/Fall_Curled.mov (rotation unverified) | unknown | 3.0 m | 71% | 100% | 100% | 100% | 100% | 100% | 100% | 16 | 11 |
| Testing/Sanawar Testing 7-22-26/Fast_Sit.mov (rotation unverified) | unknown | 11.2 m | 100% | 0% | 0% | 0% | 0% | 0% | 100% | 8 | 3 |
| Testing/Sanawar Testing 7-22-26/Legs occluded.mov (rotation unverified) | unknown | 2.3 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 16 | 13 |
| Testing/Sanawar Testing 7-22-26/Lying_legs_straight.mov (rotation unverified) | unknown | 4.2 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 16 | 7 |
| Testing/Sanawar Testing 7-22-26/Lying_straight.mov (rotation unverified) | unknown | 2.6 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 20 | 12 |
| Testing/Sanawar Testing 7-22-26/newTest.mov | unknown | 3.2 m | 97% | 86% | 90% | 93% | 87% | 86% | 100% | 9 | 8 |
| Testing/Sanawar Testing 7-22-26/normal.mov | unknown | 5.0 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 6 | 5 |
| Testing/Sanawar Testing 7-22-26/Normal_Fall_1.mov (rotation unverified) | unknown | 1.8 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 26 | 18 |
| Testing/Sanawar Testing 7-22-26/Normal_Fall_2.mov (rotation unverified) | unknown | 1.6 m | 67% | 100% | 100% | 100% | 100% | 100% | 100% | 19 | 19 |
| Testing/Sanawar Testing 7-22-26/Off_axis.mov (rotation unverified) | unknown | 1.9 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 19 | 16 |
| Testing/Sanawar Testing 7-22-26/old.mov | unknown | 3.7 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 7 | 7 |
| Testing/Sanawar Testing 7-22-26/Sit_1.mov (rotation unverified) | unknown | 15.6 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 8 | 2 |
| Testing/Sanawar Testing 7-22-26/Sit_2.mov (rotation unverified) | unknown | 10.5 m | 100% | 10% | 10% | 10% | 10% | 10% | 100% | 8 | 3 |
| Testing/Sanawar Testing 7-22-26/Sit_3.mov (rotation unverified) | unknown | 13.8 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 13 | 2 |
| Testing/Sanawar Testing 7-22-26/Standing_1.mov (rotation unverified) | unknown | 1.7 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 25 | 19 |
| Testing/Sanawar Testing 7-22-26/Standing_2.mov (rotation unverified) | unknown | 1.2 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 39 | 27 |
| Testing/Sanawar Testing 7-22-26/Standing_3.mov (rotation unverified) | unknown | 1.3 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 37 | 25 |
| Testing/Sanawar Testing 7-25-26/Backward_fall.mp4 (rotation unverified) | unknown | 2.6 m | 88% | 100% | 100% | 100% | 100% | 100% | 100% | 8 | 6 |
| Testing/Sanawar Testing 7-25-26/Chair_fall.mp4 (rotation unverified) | unknown | 1.8 m | 76% | 100% | 100% | 92% | 92% | 100% | 100% | 9 | 10 |
| Testing/Sanawar Testing 7-25-26/Fall_and_lie.mp4 (rotation unverified) | unknown | 2.2 m | 25% | 100% | 100% | 100% | 100% | 100% | 100% | 8 | 8 |
| Testing/Sanawar Testing 7-25-26/Far_fall.mp4 (rotation unverified) | unknown | 3.4 m | 89% | 100% | 100% | 100% | 100% | 100% | 100% | 7 | 5 |
| Testing/Sanawar Testing 7-25-26/Foward_fall.mp4 (rotation unverified) | unknown | 2.6 m | 55% | 100% | 100% | 100% | 100% | 100% | 100% | 7 | 6 |
| Testing/Sanawar Testing 7-25-26/Occluded_fall.mp4 (rotation unverified) | unknown | 4.1 m | 92% | 100% | 100% | 100% | 100% | 100% | 100% | 9 | 4 |
| Testing/Sanawar Testing 7-25-26/Off_axis_fall.mp4 (rotation unverified) | unknown | 2.6 m | 44% | 100% | 100% | 100% | 100% | 100% | 100% | 8 | 7 |
| Testing/Sanawar Testing 7-25-26/Side_fall.mp4 (rotation unverified) | unknown | 2.5 m | 73% | 100% | 100% | 100% | 100% | 100% | 100% | 6 | 7 |
| Testing/Sanawar Testing 7-25-26/Slow_fall.mp4 (rotation unverified) | unknown | 2.7 m | 57% | 100% | 100% | 100% | 100% | 100% | 100% | 7 | 6 |
| Testing/Sanawar Testing 8-7-26/Bed/lie.mov (rotation unverified) | unknown | 3.8 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 4 | 8 |
| Testing/Sanawar Testing 8-7-26/Bed/lie_and_immediate_stand.mov (rotation unverified) | unknown | 3.7 m | 10% | 100% | 100% | 100% | 100% | 100% | 100% | 16 | 8 |
| Testing/Sanawar Testing 8-7-26/Bed/long_lie.mov (rotation unverified) | unknown | 7.0 m | 74% | 100% | 100% | 100% | 100% | 100% | 100% | 6 | 4 |
| Testing/Sanawar Testing 8-7-26/Bed/medium_pace_lie.mov (rotation unverified) | unknown | 4.4 m | 89% | 100% | 88% | 88% | 100% | 100% | 100% | 11 | 7 |
| Testing/Sanawar Testing 8-7-26/Floor/lie.mov (rotation unverified) | unknown | 2.4 m | 90% | 100% | 100% | 100% | 100% | 100% | 100% | 16 | 13 |
| Testing/Sanawar Testing 8-7-26/Floor/lie_and_immediate_stand.mov (rotation unverified) | unknown | 2.3 m | 88% | 100% | 100% | 100% | 100% | 100% | 100% | 15 | 14 |
| Testing/Sanawar Testing 8-7-26/Floor/long_lie.mov (rotation unverified) | unknown | 2.7 m | 91% | 100% | 100% | 100% | 100% | 100% | 100% | 13 | 11 |
| Testing/Sanawar Testing 8-7-26/Floor/medium_pace_lie.mov (rotation unverified) | unknown | 2.6 m | 62% | 100% | 100% | 100% | 100% | 100% | 100% | 15 | 12 |
| Testing/Sanawar Testing 8-7-26/Floor/partly_lie_beside_bed.mov (rotation unverified) | unknown | n/a | 0% | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Testing/Sanawar Testing 8-7-26/Other/occluded_crouch.mov (rotation unverified) | unknown | 4.1 m | 50% | 100% | 100% | 100% | 100% | 100% | 100% | 9 | 8 |
| Testing/Sanawar Testing 8-7-26/Other/occluded_stand.mov (rotation unverified) | unknown | 4.1 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 10 | 8 |
| Testing/Sanawar Testing 8-7-26/Other/sit_desk.mov (rotation unverified) | unknown | 2.2 m | 93% | 100% | 86% | 93% | 79% | 100% | 100% | 13 | 10 |
| Testing/Sanawar Testing 8-7-26/Other/walk_out_and_back.mov (rotation unverified) | unknown | 2.7 m | 79% | 100% | 100% | 100% | 100% | 100% | 100% | 14 | 12 |
| Testing/Sanawar Testing 8-7-26/Sofa/lie.mov (rotation unverified) | unknown | 2.9 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 12 | 11 |
| Testing/Sanawar Testing 8-7-26/Sofa/lie_and_immediate_stand.mov (rotation unverified) | unknown | 2.9 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 13 | 11 |
| Testing/Sanawar Testing 8-7-26/Sofa/long_lie.mov (rotation unverified) | unknown | 2.3 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 18 | 14 |
| Testing/Sanawar Testing 8-7-26/Sofa/medium_pace_lie.mov (rotation unverified) | unknown | 3.1 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 13 | 10 |
| yolo_testing/held_out/Hammad Clips/Behind_Bed_HM.mp4 | unknown | 13.6 m | 32% | 65% | 65% | 65% | 63% | 65% | 100% | 2 | 4 |
| yolo_testing/held_out/Hammad Clips/Behind_Chair_HM.mp4 | unknown | 10.0 m | 64% | 92% | 92% | 92% | 92% | 92% | 100% | 4 | 6 |
| yolo_testing/held_out/Hammad Clips/Blanket_Cover_HM.mp4 | unknown | 6.0 m | 52% | 100% | 100% | 100% | 100% | 100% | 100% | 9 | 9 |
| yolo_testing/held_out/Hammad Clips/Laying_Dim_HM.mp4 | unknown | 6.9 m | 11% | 100% | 100% | 100% | 100% | 100% | 100% | 11 | 8 |
| yolo_testing/held_out/Hammad Clips/LyingDown_HM.mp4 | unknown | 4.3 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 10 | 13 |
| yolo_testing/held_out/Hammad Clips/PartiallyCovered_HM.mp4 | unknown | 5.2 m | 91% | 55% | 55% | 57% | 55% | 55% | 100% | 9 | 11 |
| yolo_testing/held_out/Hammad Clips/Sitting_Chair_HM.mp4 | unknown | 10.0 m | 100% | 97% | 97% | 97% | 100% | 97% | 100% | 3 | 6 |
| yolo_testing/held_out/Hammad Clips/Sitting_Dim_HM.mp4 | unknown | 6.4 m | 78% | 100% | 100% | 100% | 100% | 100% | 100% | 7 | 9 |
| yolo_testing/held_out/Hammad Clips/Standing_Walking_Dim_HM.mp4 | unknown | 8.6 m | 79% | 100% | 100% | 100% | 100% | 100% | 100% | 6 | 6 |
| yolo_testing/held_out/Hammad Clips/Standing_Walking_HM.mp4 | unknown | 8.2 m | 98% | 88% | 88% | 94% | 88% | 88% | 100% | 6 | 7 |
| yolo_testing/held_out/IMG_9435.MOV | unknown | 3.2 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 23 | 17 |
| yolo_testing/held_out/IMG_9439.MOV | unknown | 2.2 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 63 | 50 |
| yolo_testing/held_out/laying_dim.MOV | unknown | 3.6 m | 55% | 0% | 0% | 0% | 0% | 0% | 100% | 47 | 31 |
| yolo_testing/held_out/sitting_dim.MOV | unknown | 2.8 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 61 | 40 |
| yolo_testing/Reserved/With people/Bedroom_Fall.mov | unknown | 11.1 m | 40% | 100% | 100% | 100% | 100% | 100% | 100% | 6 | 5 |
| yolo_testing/Reserved/With people/Bedroom_Sit.mov | unknown | 6.8 m | 86% | 100% | 100% | 100% | 100% | 100% | 100% | 10 | 8 |
| yolo_testing/Reserved/With people/Bedroom_Walk.mov | unknown | 8.9 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 4 | 6 |
| yolo_testing/Reserved/With people/people_ground_mahaRoom.MOV | ground | 2.7 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 32 | 20 |
| yolo_testing/Reserved/With people/TV_Lounge_1_Fall.mov | unknown | 4.6 m | 79% | 85% | 76% | 85% | 81% | 85% | 100% | 18 | 12 |
| yolo_testing/Reserved/With people/TV_Lounge_1_Sit.mov | unknown | 3.8 m | 68% | 100% | 78% | 65% | 69% | 100% | 100% | 19 | 15 |
| yolo_testing/Reserved/With people/TV_Lounge_1_Walk.mov | unknown | 3.3 m | 54% | 53% | 36% | 29% | 31% | 53% | 100% | 11 | 17 |
| yolo_testing/Reserved/With people/TV_Lounge_2_Fall.mov | unknown | n/a | 0% | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| yolo_testing/Reserved/With people/TV_Lounge_2_Sit.mov | unknown | 7.1 m | 36% | 14% | 14% | 21% | 21% | 14% | 100% | 7 | 8 |
| yolo_testing/Reserved/With people/TV_Lounge_2_Walk.mov | unknown | 6.4 m | 57% | 0% | 0% | 0% | 0% | 0% | 100% | 9 | 9 |
| yolo_testing/Training/With people/Bedroom_Falll.mov | unknown | 7.8 m | 81% | 100% | 100% | 100% | 100% | 100% | 100% | 6 | 7 |
| yolo_testing/Training/With people/people_ground_myRoom.MOV (rotation unverified) | ground | 3.1 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 21 | 18 |
| yolo_testing/Training/With people/people_ground_myRoom2.MOV (rotation unverified) | ground | 1.7 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 29 | 22 |
| yolo_testing/Training/With people/people_mid_bedroom.MOV (rotation unverified) | mid | 3.7 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 19 | 15 |
| yolo_testing/Training/With people/people_mid_guest.MOV | mid | 3.3 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 26 | 33 |
| yolo_testing/Training/With people/people_top_bedroom.MOV (rotation unverified) | top | 2.8 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 28 | 20 |
| yolo_testing/Training/With people/people_top_loungeSit.MOV (rotation unverified) | top | 10.2 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 3 | 5 |
| yolo_testing/Training/With people/TV_Lounge_Fallll.mov | unknown | 12.0 m | 73% | 40% | 40% | 40% | 40% | 40% | 100% | 3 | 5 |
| test_footage/GAIT_Analysis_Test_Footages/Deep_Bend.mov (rotation unverified) | unknown | 7.7 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 2 | 4 |
| test_footage/GAIT_Analysis_Test_Footages/Deep_Bend_1.mov (rotation unverified) | unknown | 7.0 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 1 | 5 |
| test_footage/GAIT_Analysis_Test_Footages/Deep_Bend_2.mov (rotation unverified) | unknown | 1.8 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 20 | 17 |
| test_footage/GAIT_Analysis_Test_Footages/Deep_Bend_3.mov (rotation unverified) | unknown | 1.6 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 18 | 20 |
| test_footage/GAIT_Analysis_Test_Footages/Diagonal_Walk_1.mov (rotation unverified) | unknown | 3.0 m | 94% | 100% | 100% | 100% | 100% | 100% | 100% | 10 | 11 |
| test_footage/GAIT_Analysis_Test_Footages/Lateral_Walk.mov (rotation unverified) | unknown | 2.6 m | 89% | 100% | 100% | 100% | 100% | 100% | 100% | 14 | 12 |
| test_footage/GAIT_Analysis_Test_Footages/Shallow_Bending.mov (rotation unverified) | unknown | 2.7 m | 100% | 38% | 43% | 31% | 31% | 38% | 100% | 10 | 11 |
| test_footage/GAIT_Analysis_Test_Footages/Sit_Stand_1.mov (rotation unverified) | unknown | 2.5 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 14 | 13 |
| test_footage/GAIT_Analysis_Test_Footages/Sit_Stand_2.mov (rotation unverified) | unknown | 3.0 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 14 | 10 |
| test_footage/GAIT_Analysis_Test_Footages/Sit_Stand_SideAngle_1.mov (rotation unverified) | unknown | 6.4 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 3 | 5 |
| test_footage/GAIT_Analysis_Test_Footages/Sit_Stand_SideAngle_2.mov (rotation unverified) | unknown | 2.3 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 12 | 14 |
| test_footage/GAIT_Analysis_Test_Footages/Sit_Stand_SideAngle_3.mov (rotation unverified) | unknown | 7.2 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 8 | 4 |
| test_footage/GAIT_Analysis_Test_Footages/Stride.mov (rotation unverified) | unknown | 2.0 m | 93% | 96% | 96% | 96% | 96% | 96% | 100% | 17 | 16 |
| test_footage/GAIT_Analysis_Test_Footages/Stride_Big_Starting_Leap.mov (rotation unverified) | unknown | 1.8 m | 64% | 100% | 100% | 100% | 100% | 100% | 100% | 22 | 17 |
| test_footage/GAIT_Analysis_Test_Footages/Stride_Inconsistent_Pace.mov (rotation unverified) | unknown | 2.1 m | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 17 | 15 |
| test_footage/GAIT_Analysis_Test_Footages/Stride_Pause.mov (rotation unverified) | unknown | 2.1 m | 90% | 100% | 100% | 100% | 100% | 100% | 100% | 15 | 15 |
| test_footage/Sanawar Testing 7-22-26/Forward_fall.mp4 (rotation unverified) | unknown | 2.6 m | 55% | 100% | 100% | 100% | 100% | 100% | 100% | 7 | 6 |

## By camera height (from the clip name)

| Height | Clips | Median usable native |
|---|---|---|
| ground | 3 | 100% |
| mid | 2 | 100% |
| top | 2 | 100% |
| unknown | 110 | 100% |
