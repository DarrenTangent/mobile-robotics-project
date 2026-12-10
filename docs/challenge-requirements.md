# Mobile Robotics Course Challenge requirements

The robot must search an unfamiliar arena, report each target’s class and location, and leave through the gate indicated by the exit sign. The run is capped at 20 minutes. Page references point to the [challenge transcription](challenge-transcription.txt). The verification column gives proposed team checks.

## Robot requirements

| ID | Requirement | Proposed verification | PDF page |
| --- | --- | --- | --- |
| MIS-01 | Start with only the arena dimensions and entry point as advance information about the run. | Start from the supplied entry point with an unfamiliar layout and exit. Check the inputs provided at startup. | 3 |
| MIS-02 | Search the disaster area autonomously. Use current perception to guide motion during the run. | Observe a run without manual steering. Change an obstacle location between trials and observe the robot respond to the new layout. | 3–4 |
| PER-01 | Detect target objects and classify them using the four challenge labels listed below. | Compare detections and labels against the targets placed in the arena. | 4, 6–9 |
| PER-02 | Report the class and location of each detected target. | Match each report to the corresponding target and its known location. Apply the course’s location tolerance once confirmed. | 3 |
| NAV-01 | Actively avoid obstacles during autonomous search and exit navigation. | Observe both phases and record obstacle contacts. | 4, 10–11 |
| EXT-01 | Detect the exit sign in the arena and read the gate color it specifies. | Compare the robot’s detected color with the color indicated by the sign. | 11 |
| EXT-02 | Locate the gate indicated by the sign and navigate to it autonomously. Leave the arena through that gate after finding all possible targets. | Verify the selected gate against the sign. Observe the exit crossing and compare the targets found before exit with the course’s search-completion criterion once confirmed. | 3–4, 11 |
| MIS-03 | Complete the mission within the 20-minute cap. Minimize elapsed mission time. | Time the full run using the course’s start and end events once confirmed. | 3–4 |

## Target labels

| Label | Target type | Example cues in the brief | PDF page |
| --- | --- | --- | --- |
| `SAFE` | Normal survivor | Standing, one arm raised, requesting assistance | 6 |
| `INJURED` | Injured survivor | Sitting against an obstacle, holding an injury | 7 |
| `HOSTAGE` | Hostage | Kneeling, hands behind head, fearful posture | 8 |
| `THREAT` | Threat actor | Standing near a hostage, pointing or crossing arms, dominant posture | 9 |

The brief gives these poses as examples. The labels are the class names the robot reports.

## Arena configuration

| Feature | Specification | PDF page |
| --- | --- | --- |
| Arena | 20 m × 20 m | 5 |
| Boundary markers | Black duct tape or cardboard sheets | 5 |
| Start zones | Red, blue, green, and yellow, each 3 m × 3 m | 5 |
| Central search area | 10 m × 10 m | 5 |
| Buffer corridor | Slide text specifies 2–3 m around the search area. The diagram labels a minimum 3 m buffer by each start zone. | 2, 5 |

## Scoring stated in the brief

- Mission 2 is graded on the number of obstacles bumped. (p. 10)
- Mission 3 is graded on successful exit-sign detection, autonomous navigation to the exit, and the number of obstacles bumped. (p. 11)
- The problem statement calls for the shortest possible run subject to the 20-minute cap. (pp. 3–4)

## Mission controller inputs and decisions

These are derived responsibilities for a ROS 2 mission controller. Endpoint names and message types are implementation choices.

| Controller input | Controller decision or output | Related requirements |
| --- | --- | --- |
| Arena dimensions and entry point | Start the autonomous search and issue navigation goals. | MIS-01, MIS-02 |
| Target class and location estimates | Include the target in the mission report and continue searching. | PER-01, PER-02 |
| Exit-sign detection and gate color | Record the indicated color. Use it to select the gate when the search is complete. | EXT-01, EXT-02 |
| Search completion and gate location | Start the final navigation leg and determine mission completion from the exit crossing. | EXT-02 |
| Navigation outcome and elapsed time | Track whether the run completed within the cap. | NAV-01, MIS-03 |

## Scoring-sheet clarifications and open questions

The sections above describe the original challenge brief. Use the [27 November scoring sheet](scoring-transcription.txt) for scored runs where the instructions differ.

| Topic | What the scoring sheet specifies | Section |
| --- | --- | --- |
| Search and targets | The arena contains 12 cardboard standees. Classification and localization are scored independently. Target reports still count if the car fails to exit. | §§1, 3.1–3.3, 4.4 |
| Target reports | Write one onboard file of `(x, y, class)` entries for judges to copy after the run. Use metres in the supplied world frame and a localization tolerance of 0.75 m. Only the first 12 entries count. For duplicate reports, the closest position counts and judges may void conflicting classes. **The [latest instruction](#latest-instruction-answer-file-format-and-coordinates) replaces the line format, units and frame.** | §§3.3–3.4, 4.3 |
| Exit clue and completion | A colored star on one target identifies one of the other three corner zones. Entering the chosen zone ends the run once the whole car is inside. Reaching the correct zone within the cap earns the evacuation bonus. | §§3.1, 3.6, 4.3–4.4 |
| Timing | The clock starts when the car first moves. Each run is capped at 10 minutes. The session lasts 13 minutes and only its last run counts. A restart clears the answer file and resets the run clock and penalty counts. | §§3.1, 4.2–4.3 |
| Contact penalties | Each bump into an obstacle, wall, or target costs one point, up to five points per run. A continuous scrape counts as one bump. Moving an object more than 10 cm counts as two. | §4.1 |
| Arena | About 7 m × 10 m, with four 1.5 m × 1.5 m corner zones. Standees are at least 1 m from any zone. The three to five obstacles have at least 0.8 m of clearance between any two. | §4.4 |

### Latest instruction: answer file format and coordinates

Received 10 December 2026. It replaces the scoring sheet's `(x, y, class)` in metres and its start-zone world frame (§§3.3–3.4). The instruction as given:

> For the coordinate system, the red corner of the room (where the mat corner meets the two walls) is (0,0). +x is along the shorter edge (638cm). +y is along the longer edge. So yellow's edge touching the wall corner is (638, 0). Green is (0, 972), Blue is (638, 972).
>
> Please report your targets as a csv file in the following format-
>
> ```
> target_1, x_1, y_1
> target_2, x_2, y_2
> ```
>
> For example
>
> ```
> INJURED, 24, 37
> HOSTAGE 130, 248
> ```

What it means for the answer file:

| Item | Value |
| --- | --- |
| File | CSV, one target per line |
| Line | `CLASS, x, y`: class first, then x and y |
| Class spelling | Upper case, as in the example: `SAFE`, `INJURED`, `HOSTAGE`, `THREAT` |
| Units | Whole centimetres. The corner coordinates (638, 972) are in cm. |
| Origin | (0, 0) at the red corner, where the mat corner meets the two walls |
| Axes | +x along the short edge to yellow (638, 0); +y along the long edge to green (0, 972); blue at (638, 972) |

The second example line, `HOSTAGE 130, 248`, has no comma after the class. We take that as a typo and write a comma on every line, as in the first example and the template. The 0.75 m tolerance and 12-entry limit from the scoring sheet are assumed to still apply.

`yolo_perception`'s `report_node` writes this format to `~/sar_report/targets.csv` (see its [README](../yolo_model/yolo_perception/README.md#target-report-the-judges-file)).

### Questions for the course staff

- Can target classes repeat, and will the class distribution be given before the run?
- Is there a required filename for the answer file? The [latest instruction](#latest-instruction-answer-file-format-and-coordinates) gives the format and frame but no name.
- How do judges match reports to standees for classification when the reported position falls outside the 0.75 m tolerance? Do unmatched entries incur any deduction beyond using one of the first 12 slots?
- What does the colored star look like at course scale? What are its size, placement, and expected color appearance?
- If the whole car enters the wrong zone and ends the run, does it earn any exit-time points? The sheet explicitly ties the evacuation bonus to the correct zone.
