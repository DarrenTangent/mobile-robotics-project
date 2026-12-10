# first_responder_bringup

Launch files that start the robot: the ZED camera with the robot's TF tree, the premap phase, and the run stack. No nodes of its own.

Target: ROS 2 Foxy on the Jetson with ZED SDK 4.0.8 and zed-ros2-wrapper 4.0.8; Humble on laptops.

## Build

```bash
colcon build --packages-select first_responder_bringup
source install/setup.bash
```

Only `zed_wrapper` and `tf2_ros` are package dependencies. The other packages are looked up at launch time, and only when their toggle is on.

## TF tree

```
map ──► odom ──► zed_camera_link ──► base_link
                        │
                        └──► zed_camera_center ──► zed_left_camera_frame ──► zed_left_camera_optical_frame
                                              │                        └──► zed_imu_link
                                              ├──► zed_right_camera_frame ──► zed_right_camera_optical_frame
                                              └──► zed_baro_link, zed_mag_link, ... (sensors)
```

| Transform | Publisher | Kind |
| --- | --- | --- |
| `map` → `odom` | Localisation, `car_localization` `localization_node` (`tf_mode: map_to_odom`) | dynamic |
| `odom` → `zed_camera_link` | ZED wrapper, `/zed/zed_node` (`pos_tracking.publish_tf: true`) | dynamic, visual-inertial odometry |
| `zed_camera_link` → `base_link` | `first_responder_bringup` `zed.launch.py`, `static_transform_publisher` `base_link_from_camera_tf` | static, inverse of the `cam_*` args |
| `zed_camera_link` → `zed_camera_center` → camera and sensor frames | ZED `robot_state_publisher` (`/zed/zed_state_publisher`) from the wrapper's URDF | static |
| `zed_left_camera_frame` → `zed_imu_link` | ZED wrapper (`sensors.publish_imu_tf`) | static |

The ZED does **not** publish `map` → `odom`: `zed.launch.py` passes `publish_map_tf:=false`, and `config/zed_overrides.yaml` sets `pos_tracking.publish_map_tf: false`. Localisation owns that link (one publisher per transform, see the [contracts README](../first_responder_interfaces/README.md)).

Every frame has exactly one parent. Nothing should publish `base_link` → `zed_camera_link`, or `odom` → `base_link`: that would give a frame a second parent.

### Why base_link is below the camera frame

In zed-ros2-wrapper 4.0.8 the odometry child frame is hard coded: `mBaseFrameId = mCameraName + "_camera_link"` in `zed_components/src/zed_camera/src/zed_camera_component.cpp` (tag `humble-v4.0.8`). There is no `pos_tracking.base_frame` parameter in that version, and the wrapper's URDF (`zed_wrapper/urdf/zed_macro.urdf.xacro`) has `zed_camera_link` as its root link. So `base_link` cannot be the odometry child; it hangs off `zed_camera_link` as a static child instead. Lookups such as `map` → `base_link` work the same.

### ZED wrapper settings used (source: stereolabs/zed-ros2-wrapper, tag `humble-v4.0.8`)

| Setting | Where it is defined | Value here |
| --- | --- | --- |
| launch arg `publish_map_tf` → `pos_tracking.publish_map_tf` | `zed_wrapper/launch/zed_camera.launch.py`, `zed_wrapper/config/common.yaml` ("publish `map -> odom` TF") | `false` |
| launch arg `publish_tf` → `pos_tracking.publish_tf` | same ("publish `odom -> camera_link` TF") | `true` |
| launch arg `publish_urdf` | `zed_camera.launch.py` (starts `robot_state_publisher` with the camera URDF) | `true` |
| launch arg `ros_params_override_path` | `zed_camera.launch.py` (YAML loaded after `common.yaml` and `<model>.yaml`) | `config/zed_overrides.yaml` |
| `pos_tracking.map_frame`, `pos_tracking.odometry_frame` | `common.yaml` | `map`, `odom` (wrapper defaults) |
| launch arg `camera_name` | `zed_camera.launch.py`: node namespace and frame prefix | `zed` |

The 4.0.8 release is tagged `humble-v4.0.8` (there is no `v4.0.8` tag); its README lists Foxy and Humble.

### Camera offset ([CHECK])

`zed.launch.py` takes the pose of `zed_camera_link` in `base_link`:

| Arg | Default | From |
| --- | --- | --- |
| `cam_x` | `0.175` m forward | Localisation's `vo_cam_in_base` |
| `cam_y` | `0.0` m left | |
| `cam_z` | `0.135` m up | mapping.yaml `robot.camera_height_m` |
| `cam_roll`, `cam_pitch`, `cam_yaw` | `0.0` rad | camera assumed level and facing forward |

All are [CHECK]. `zed_camera_link` is the screw hole under the camera. `camera_height_m` is the lens height; on a zed2i the lens (`zed_camera_center`) is 0.015 m above the screw hole, so with `base_link` on the floor `cam_z` is about 0.12 m. Agree with Localisation and Navigation where `base_link` is (floor under the rear axle, centre of the footprint, ...). Check with:

```bash
ros2 run tf2_ros tf2_echo base_link zed_camera_center
ros2 run tf2_tools view_frames      # Foxy: ros2 run tf2_tools view_frames.py
```

## Launch

### ZED only

```bash
ros2 launch first_responder_bringup zed.launch.py [camera_model:=zed2i] [cam_x:=0.175] [cam_z:=0.135]
```

| Arg | Default | |
| --- | --- | --- |
| `camera_model` | `zed2i` | passed to `zed_camera.launch.py` |
| `camera_name` | `zed` | keep `zed`: other packages use `/zed/zed_node/...` |
| `zed_params` | `config/zed_overrides.yaml` | `ros_params_override_path` |
| `start_zed` | `true` | `false` publishes only `zed_camera_link` → `base_link` |
| `base_frame` | `base_link` | |
| `cam_x` ... `cam_yaw` | see above | |

### Premap phase

```bash
ros2 launch first_responder_bringup premap.launch.py [output_dir:=~/premap/run3]
```

Starts `zed.launch.py`, `mapping_package premap.launch.py zed:=false`, `mission_control mission_controller`, `mission_control dashboard.launch.py` and `car_control car_control.launch.py`. Toggles (all default `true`): `zed`, `mapping`, `mission`, `dashboard`, `car_control`. Other args: `namespace`, `mission_params`.

### Run phase

```bash
ros2 launch first_responder_bringup run.launch.py \
    map:=~/premap/run2/prior_map.yaml weights:=/abs/path/best.pt start_zone:=red
```

| Toggle (default `true`) | Starts | Needs |
| --- | --- | --- |
| `zed` | `first_responder_bringup zed.launch.py` | |
| `mapping` | `mapping_package live_map.launch.py` | `map` |
| `localization` | `car_localization localization_node` with `car_localization/config/localization.yaml` | package `car_localization` |
| `perception` | `yolo_perception perception.launch.py` | `weights` |
| `navigation` | `first_responder_navigation navigation.launch.py` | `start_zone` |
| `mission` | `mission_control mission_controller` | |
| `dashboard` | `mission_control dashboard.launch.py` | |
| `car_control` | `car_control car_control.launch.py` | |

| Arg | Default | |
| --- | --- | --- |
| `namespace` | `''` | robot namespace for every package except the ZED wrapper |
| `map` | `~/premap/prior_map.yaml` | prior map for `live_map` |
| `weights` | `''` | YOLO weights, absolute path; launch fails if empty while `perception` is on |
| `start_zone` | `''` | `red`, `blue`, `green` or `yellow`; launch fails if empty while `navigation` is on |
| `localization_params` | `''` | empty uses the package's `config/localization.yaml` |
| `mission_params` | `''` | optional params file for `mission_controller` (zone bounds, exit poses) |

In both phase launches, arguments of the included files that are not declared there pass through by name, for example `cam_x:=0.18`, `camera_model:=zed2`, `debug_image:=true`, `host:=tailscale`, `arena_origin:=...`, `rviz:=true`.

## ROS_DOMAIN_ID: run everything on domain 0

`car_control/launch/car_control.launch.py` sets `ROS_DOMAIN_ID` to empty (domain 0) for the micro-ROS agent. So every node must run on domain 0, including nodes on laptops (dashboard, RViz). With `car_control` on, `run.launch.py` and `premap.launch.py` also set `ROS_DOMAIN_ID` empty for all their nodes, so the stack does not split across domains. On other machines: `unset ROS_DOMAIN_ID` or `export ROS_DOMAIN_ID=0`.

## Topics this relies on

- ZED odometry: `/zed/zed_node/odom` (`nav_msgs/Odometry`, `header.frame_id: odom`, `child_frame_id: zed_camera_link`). `car_control.launch.py` remaps `car_control_test`'s `camera/odom` to it.
- ZED cloud: `/zed/zed_node/point_cloud/cloud_registered`.

## Known issues and open questions

- The ZED odometry message describes `zed_camera_link`, not `base_link`. Localisation computes `map` → `odom` as `T_map_base * inverse(T_odom_base)` using that message's pose as `T_odom_base`; with the camera 0.175 m ahead of `base_link` this puts `map` → `odom` off by the offset (rotated by the heading). Localisation should take `odom` → `base_link` from TF instead, or apply `vo_cam_in_base`. Its velocity (`twist`) is also in `zed_camera_link`.
- The `odom` origin is where `zed_camera_link` was at start, not `base_link`: at start `base_link` sits at about (-0.175, 0, -0.135) in `odom`. Mapping's premap treats the odom origin as the start position; the difference is the camera offset.
- `localization.yaml` keys its parameters as `localization_node:`. With a non-empty `namespace` that key may not match `/<namespace>/localization_node` on Foxy; use `/**/localization_node:` or `/**:` there if a namespace is used.
- Not run on the robot: TF, launch arguments and pass-through are untested with ROS installed.
