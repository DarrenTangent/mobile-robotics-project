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

## Questions to confirm with the course staff

- What counts as finding “all possible targets”? Is the target count known, can classes repeat, and what search coverage qualifies as complete?
- What format, coordinate frame, and location tolerance apply to target reports? When and where must the robot submit them?
- What does the exit sign look like, which gate colors are possible, and what physical condition counts as exiting?
- What events start and stop the timer? What happens at the cap if the robot has yet to exit?
- How are obstacle contacts counted and weighted? Is there a separate perception rubric or a penalty for false positives?
- Does the minimum 3 m buffer by the start zones describe a separate clearance from the 2–3 m corridor around the search area?
