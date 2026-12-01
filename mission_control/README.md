# mission_control

**Owner:** Ryan

The Mission Controller runs the search-and-rescue mission. It picks which viewpoint or zone to visit next, reads the exit sign, and decides when to leave.

## Interfaces with the Navigation Stack

- Sends goal poses to Navigation through the Nav2 `NavigateToPose` action and gets back succeeded / failed / cancelled / timed out.
- Calls the Navigation **Cost Service** for the estimated driving time to candidate goals and exit zones.

_Owner: please add setup, nodes and topics._
