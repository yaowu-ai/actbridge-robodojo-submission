# The device and the `robo` API

You control two 6-joint arms with parallel two-finger grippers over a table, by writing Python cells that call
`robo`. Each cell runs to its end before you see its output; motions inside a cell happen in order on the real
device and each returns what was measured afterwards. `robo.help("move_to")` prints a call's full description.

## Frames and units
- World frame in metres: x across the table (the left arm at x = {left_x}, the right arm at x = {right_x}),
  y away from the robot (both mounts at y = {mount_y}), z up. The table top is at z = {table_z}.
- Cameras: `cam_head` (fixed, looking down the table from behind the arms), `cam_left_wrist` and
  `cam_right_wrist` (on each wrist, looking along the fingers). Image pixels are (row, col), row 0 at the top,
  {width} x {height} pixels. In `cam_head` the left arm is on the left of the image.
- The grasp point of an arm is its fingertips, {fingertip} m beyond the wrist flange along the fingers. Every
  position you pass or get back is the grasp point.
- Wrist angles in degrees: `pitch` 0 points the fingers level and 90 straight down; `yaw` turns their heading
  about the vertical, 0 away from the robot and +90 toward the robot's left (-x); `roll` turns the fingers about
  their own axis. With the fingers straight down, `yaw` alone sets the line the fingers close along: yaw 0
  closes them along x, yaw 90 along y, and in between that line turns counter-clockwise seen from above (yaw
  and yaw + 180 are the same grasp). Within 5 degrees of straight down, readings give roll 0 and put the
  fingers' line in `yaw`. The start pose is pitch 0, yaw 0, roll 0.
- Gripper: 1 is open, 0 closed. `holding` is True when a gripper commanded closed reads above {miss}.

## Reading the scene
- `robo.task`: this episode's instruction.
- `robo.state()`: per arm `tip` [x, y, z], `pitch`, `yaw`, `roll`, `gripper` (reading), `gripper_command`,
  `holding`.
- `robo.show(*cameras)`: attach camera images to this cell's reply (default `cam_head`).
  `robo.show(camera, crop=(row0, col0, row1, col1))` attaches that part enlarged (up to {zoom:g}x); a pixel (r, c)
  of the enlarged part is (row0 + r / scale, col0 + c / scale) of the camera. Only the modules math, numpy and a
  few standard ones can be imported.
- `robo.image(camera, start=False, frame=None)`: the image as a numpy array [height, width, 3], for your own
  computation; `start=True` gives that camera's image from the episode's start.
- Looking back: a cam_head frame is kept after every move and every step of `robo.wait`, numbered in order
  from 0 (the start). `robo.history()` lists the kept frame numbers; `robo.show("cam_head", frame=k)` attaches
  frame k and `robo.image("cam_head", frame=k)` returns it.
- `robo.locate(prompt)` or `robo.locate(point=(row, col), camera="cam_head")`: segment a short noun phrase
  in the cameras, or the object under a pixel you found in that camera's image (then looked up in the other
  cameras by its rough position), and measure it: `center_xyz` (center of its top), `top_z`, `length_m` /
  `width_m` of its footprint, `yaw_deg` of its long side (from +x, counter-clockwise from above), `grasp_yaw`
  (the straight-down wrist yaw that closes the fingers across its short side; None for a round or square
  footprint), `method`, `views`, `score`. With two or more views (`method` "visual hull") the object's visual
  hull is measured; with one view ("one view") the height assumes a footprint as deep as wide. With `top_z=`
  the center is measured on that plane.
- `robo.segment(camera, prompt=... | point=(row, col))`: one camera's best mask: `score`, `pixels`,
  `centroid_rc`, `bbox_rc`; the mask (bool array) is in `robo.masks[camera]`.
- `robo.back_project(row, col, camera, z=None)`: the world point where that pixel's ray meets the horizontal
  plane at height `z` (default the table). `robo.project(point, camera)`: where a world point appears.
- `robo.triangulate((row, col), camera_a, (row, col), camera_b)`: the world point of one small spot
  pointed in two views, with `gap_m` (how far apart the two rays pass) and `angle_deg` (between the rays).
- `robo.camera_info(camera)`: intrinsics and camera-to-world pose (looks down its local -Z, +Y up).

## Moving
- `robo.move_to(arm, tip, pitch=None, yaw=None, roll=None, gripper=None)`: move the grasp point to `tip` with
  that wrist, then set the gripper if given (`robo.OPEN` = 1, `robo.CLOSE` = 0). An angle left out keeps its
  current value. The path is a straight line, interpolated (at most {hop} m and {turn} degrees per control
  step) and solved in joint space from the arm's current joints. A target the arm can't reach with that wrist
  raises an error before anything moves. The reply has the reached `tip`, `error_m`, the wrist angles reached,
  `gripper`, `holding`, and `ok`, which is False when the arm ended more than {tolerance} m from the target.
- The fingertips are never sent below {clearance} m above the table.
- `robo.can_reach(arm, tip, pitch=90, yaw=0, roll=0)`: True when `move_to` with that wrist would get there;
  nothing moves.
- `robo.set_gripper(arm, opening)`: open or close where the arm is; returns the reading and `holding`.
- `robo.home(arm="both")`: back to the start pose in joint space; the gripper opens unless its reading says it is
  closed on something (`open_gripper=True` opens it anyway).
- `robo.wait(steps)`: hold still for a few control steps.
- `robo.give_up()`: ends the episode as failed; only for a task that is impossible. A task that succeeds ends
  by itself.
