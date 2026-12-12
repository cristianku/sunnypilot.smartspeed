"""From the drives to the brain's training: what every frame of a drive teaches, and what it may look at.

What it is for. The brain learns the speed to hold from the driver: at every frame his speed as the dashboard showed it,
unless a person blocked it in Speed review (annotations/speed_review.sqlite). None of this
changes anything by itself. It reaches the network only as an answer on a frame: the training compares the answer with what
the network said, and that error moves the weights (brain_net.brain_loss). This module makes those answers. It reads the
databases and writes nothing: no training, no GPU.

The drives (training_routes): every dashcam drive with a finished scan (drive_review.sqlite, its span known) and its
frames (derived/frames), always, each whole (his rule of 9 Nov 2026 evening: the switch "OK for brain training" of #9
went again, since the signs the brain is given are the networks' anyway and get better as they learn). A dashcam drive
(speed_review.dashcam_drive) is one where openpilot was passive in every carParams (sunnylink › Toggles › "Enable
sunnypilot" off, or dashcamOnly) and never engaged: he drove alone, so his speed is his. Assisted drives contribute
only automatically selected or manually corrected intervention intervals; context has no target.
Without such an interval they stay out, as do purported dashcam drives whose logs show openpilot, MADS or controlsd
on anyway (speed_review.engaged_series). The same rule applies to drives from comma connect (connect_fetch):
the driver's speed is the answer on a dashcam drive or a handover on an assisted drive. The sign classifier learns
from every drive. A drive is labelled by being driven: one
without a block or a mark is a drive like the others.

A drive here is its frames in drive order, each on the comma's clock by the encode index (drive_logs.frame_time): labels
and frames meet on logMonoTime, never on a count of seconds. Two rates (dataset's rate):

- 1 Hz, the brains before 7 Nov 2026: the frames of derived/frames, the road-type network's pictures (PIL);
- RATE_HZ (4 a second): every reading of speedvisiond, as the brain steps on the car. The frames of a second are its 1 Hz
  frame and the three readings after it (VIDEO_STEP decoded frames apart), each with its partition and area, so that the
  frozen split stays the one it was frozen on. Their pictures are vision.BrainInput's of the same NV12 frame as the car's,
  made while the signs are read (road_type_signs, pictures=True): a frame without its picture has no answer.

The speed (speed_answers): the driver's speed at the frame (speed_review.driver_speed: the dashboard's, vEgoCluster or vEgo
+ the car's offset, in whole km/h, the same numbers Speed review draws), or the speed of a block that holds there. Class i
is i + 1 km/h, SPEED_CLASSES of them up to BRAIN_MAX_KPH, and no class 0: the car reads 0 as "unknown". Out of the loss,
each with its reason:

- no_speed: the logs give no speed there (before the first carState, a hole);
- stopped: the answer is below 1 km/h, which has no class;
- cruise: a machine held the speed, not his foot: openpilot's longitudinal (carControl.longActive), or the car's cruise
  (carState.cruiseState.enabled) with the gas not pressed (speed_review.machine_held). A block of his still answers there;
- left_out: inside a block with no speed, a person took those moments out;
- boundary: EDGE_SECONDS around the edge of a block where the answer jumps, since a tap is only so exact (a block with the
  dashboard's own speed at its edge is no jump, and the dashboard's speed changing from step to step is never one);
- no_frame: no picture, or a frame the encode index lacks;
- outside_review: context around an intervention, outside the selected interval.

The roadworks (works_answers), a target of 1 or 0 and a weight of 1 or 0, apart from the speed:

- inside a mark with an end: 1;
- from the start of the drive to speed_works_checked, outside the marks: 0, a person went through it;
- anywhere else: out of the loss. A stretch with no mark is not verified, it is not "no works";
- from the start of a mark with no end, and EDGE_SECONDS around every tap: out of the loss.

A mark is an answer whoever wrote it: a person, nnslr tunnels (reviewer 'osm') or the road labeler (reviewer net/<run>,
nnslr_tools.road_labeler, only where the head of that kind passed its gate), his rule of 9 Nov 2026: nobody confirms the
labeler's marks, a person corrects them where they are wrong (removes, moves, marks again), and a person's word always
wins because the labeler never writes over it. The labeler's own training leaves its marks out (road_labeler_data).

The two answers never touch: the end of works says nothing of the speed, and no code turns one into the other.

The road type (type_answers): one of road_types.ROAD_TYPES a frame (at 1 Hz: the readings of a second take the type of
its frame), as road_types.load_road_types gives it and Speed review shows it: the map's (nnslr road-types,
derived/road_types), the road labeler's over it where it is sure (derived/road_labeler_types, no confirmation), a
person's corrections over both (annotations/road_types, set in Speed review). typed_by_person is true only where a
person set it. It is an answer of a head only the training has (brain_net's type_head), never an input: the car never
reads the map, and here the map only makes labels offline, as AGENTS.md wants. With types (dataset's types, his rule of
8 Nov 2026, "only the drives where we have the road type"), a frame without a road type answers nothing at all: the
map's search not run on the drive, a road the map does not name (a car park nobody set), or "can't tell". All its
weights are 0, its speed out as no_road_type; it still runs through the memory, as the rest of the drive does.

The kinds of road (road_answers): the same answer, kind by kind (road_kinds: a narrow road, a country road, a gravel road,
potholes, speed bumps, a person or a vehicle crossing our path, and those a person added in Speed review), from that
kind's marks and its own "checked to here". A frame can be of several kinds at once: one column a kind, each with its
target and its weight, and a kind nobody went through has none. The crossings (speed_review.EVENT_KINDS) are answered as
every kind, but out of the loss only within EVENT_EDGE_SECONDS of their taps (a crossing lasts a few seconds,
edge_seconds), and the training weighs them more (brain_train.road_pos_weight). The road users' answers of 12 to 17 Nov 2026 (a COCO detector's and a rule of crossings,
for a users_head) went with #112.

Whose road a speed sign is of (applicability_answers, #89, Cristian's rule of 15 Nov 2026: applicability is a head of
the brain, trained on our reviews). For each of the SIGN_SLOTS slots of sign_slots (#110; the columns of sign_boxes
until 17 Nov 2026), 1 when the speed sign the brain is given in that slot is of another road, 0 when it is of ours, and a weight of 1 only where a reviewed box says so:
the boxes of the dataset (annotations/objects.jsonl, what Import sign reviews writes) of the families the applicability
network learns, given to our road or to another by a person or an AI review (context_experiment.ownership_target;
unresolved has no label). A reviewed frame is one of the 20 a second of the video, a reading one in VIDEO_STEP: its
boxes go to the reading nearest to it (at most 2 frames, 0.1 s, away), and each column takes the label of the reviewed
box that covers its sign (APPLICABILITY_IOU of overlap with the box SignNet gave). A slot is the car's own rule
(brain_inputs.SlotInputs.chosen), never a copy of it. A sign SignNet did not find, or one left out of the slots,
teaches nothing: the head answers of what the brain is given. It is an answer of a head
only the training has (brain_net's applicability_head), measured only against the reviews (brain_train). No
applicability network reads the brain's signs since 15 Nov 2026 (#90): every sign read goes to the brain, as on the car,
and the brain learns whose road it is of from the car's motion and the picture. A drive read with one before (the
record's 'other_road' and 'other_boxes') gives a brain that learns it the boxes of every speed sign read too
(other_road_boxes, all_readings).

No limit ahead. The brains of 7 to 11 Nov 2026 were also taught the next limit and the metres to it, from the signs our
networks read on the pictures a second time with Sign review over them. Since 12 Nov 2026 the speed to hold is the
brain's only word to openpilot, and it lowers that speed itself before a sign (his rule): no such answer is made, and
the second reading of the signs it came from is gone.

The split (frame_partitions) is the frozen one, data/splits/speed-brain-split.json, never computed again: a drive of the
freeze joins it frame by frame through speed-brain-frames.json, and one whose frames changed is left out of the dataset with
a line in the log (FramesChanged), never put back by its areas; a later drive goes by the area of each frame, and an area
the freeze never saw is train, or buffer next to a held-out one or without any position. It is a mask on the loss: a drive
stays whole, so that its memory runs through it as on the car.

Works sites stay whole (keep_sites_whole): a site with a frame in test or validation, SITE_MARGIN_S around it, has no
frame in train, and neither has any other site on those areas, on another drive too. So the measure is on sites the
network never learned, approach and exit included.

The inputs (drive_inputs), one group each so that a comparison can leave one out, all made only from what comes at or
before the frame:

- signs, plate, plate_hours, plate_wet, hour, lead, country, pedals, speed, engaged, sign_distance, motion, road_signs,
  sign_boxes, light_boxes, country_iso, hour_tz, sign_slots: what the car has,
  described in sunnypilot/speed_limits/brain_inputs.py. A drive not read yet has its signs unknown throughout. The hour and the country come from the last fix at or before the frame
  (merged['gps']), the country through the borders (gps.py): a frame never takes the country of a later fix. The lead comes
  from the series of the logs, which leave out a change under 2 m or 2 km/h (drive_extract): a little coarser than the car's.
  The pedals are in the last second, from the same carState (_pressed, as brain_inputs.PedalInputs does on the car).
  engaged goes through the car's own brain_inputs.EngagedInputs with the changes of sd_enabled, gas and brake in their
  order (engaged_inputs). sign_distance is the car's vision.SignDistance given every reading with its boxes and vEgo on a
  grid of SPEED_GRID_SECONDS, asked at each frame as speedvisiond asks it at each step (sign_distance_inputs); unknown on a
  drive read before the boxes were kept. motion goes through the car's brain_inputs.MotionInputs with the changes of the
  turn signals, the steering wheel and the yaw rates (drive_extract: steer within 1 degree, yaw within 0.5 deg/s), the values
  still held given again at each frame (motion_inputs); unknown on a drive whose logs were read before they were kept.
  road_signs is every other sign of those readings through the same SignInputs (road_sign_inputs): no kind picked out.
  sign_boxes is where the signs of each reading are in the picture and how big, through the car's brain_inputs.BoxInputs
  (box_inputs): the record's boxes, which are SignNet's in the pixels of FRAME_SIZE, the car's frame, of the same signs the
  car gives its own (sure enough, of our road; for a brain that learns whose road a sign is of, other_road_boxes, every
  sign read sure enough, those of another road too: all_readings). The record keeps only the readings with a sign, and every frame here is a
  frame the reader read: one with no reading in the record had no sign, so its columns are empty, as on the car. Zeros on a
  drive read before the boxes were kept: check_drives refuses it. light_boxes is the traffic lights of the same readings
  and boxes through another BoxInputs, a channel for each light (red, amber, green, off): zeros until the drives are read
  by a cutter and a classifier that know the lights (those of 11 Nov 2026 do not). sign_slots is the same signs as
  sign_boxes, one by one with their numbers, through the car's brain_inputs.SlotInputs (box_inputs, #110).

They are made by the car's own file, sunnypilot/speed_limits/brain_inputs.py, loaded here by its path (BRAIN_INPUTS): what
the network learns on is what it gets on the car, and the checkpoint keeps the file's hash.

pedals, speed and engaged are made but never learned (LEFT_OUT): the answer is the driver's own speed, so with his pedals
and the car's speed among the inputs the network learns to follow the car instead of the road, and the car's speed is what
the network itself decides on the car. The brain trained with them on 10 Nov 2026 did just that on the road: it followed
his speed. The measure still reads them (drive['inputs'], never packed): the frames with no gas, and the ones with the car's
speed far from the answer. The measure's own speed is the dashboard's (drive_logs.dashboard_speed: vEgoCluster, or vEgo +
3 km/h on a Peugeot log without it), in the units of the answers.

sign_distance is made and no longer learned either (LEFT_OUT since 12 Nov 2026, his rule): no metres worked out by a
formula go into the brain, which gets the boxes of the signs as they are (sign_boxes). The brain of 11 Nov 2026 took it:
its checkpoint says so, and its replay and its export still pack it.

sign_boxes is made and no longer learned either (LEFT_OUT since 17 Nov 2026, #110): it kept only the tallest box of
each of 8 columns and no number, so two speed signs side by side were one and the brain could not tell which limit was
where. A brain of today takes sign_slots, each sign with its km/h; the brains trained before keep sign_boxes.

country and hour are made and no longer learned either (LEFT_OUT since 13 Nov 2026, #81): they knew only the countries of
his drives (6, and 5 for the hour). country_iso and hour_tz take the whole world: every ISO code, and the local hour from
the real time zones, the zone of the country nearest to the last fix. The brains until 13 Nov took the old two.

The sequences (drive_chunks, learning_pieces): the whole drive in order, state carried from piece to piece, so that
approach, crossing and exit are one sequence and the network sees only the past, as on the car. The pieces only bound the
gradient, and they never mix train with the rest: nnslr_tools.brain_train. The memory starts again after MEMORY_GAP_SECONDS
without a frame (memory_cuts), as on the car.

The hour in training (epoch_drives). Nearly every drive is by day, so the real hour says which drive a frame is from and
nothing of the speed, unless a plate gives it a meaning. So every epoch a drive takes a clock moved by a random number of
hours, one for all its frames, since on the car the clock runs on: both clocks move (HOUR_GROUPS: hour and hour_tz, of
which a brain learns one). A drive with a plate of hours on frames of train keeps its real clock: there the hour is part of
the answer. Validation and test always have the real one.

The night copies (night_copy). A plate of hours read outside them, with his speed above the number, says only that the
number does not hold now. Nothing shows when it does, and drives after 22:00 are few. So such a drive goes through the epoch
once more with its clock moved into the plate's hours, and on those frames the answer is the number: the same pictures, made
only here, nothing on the car, and no answer on roadworks. The plate's hours are the ones the reader read (plate_hours), the
night (NIGHT_FROM to NIGHT_TO) when it read none. Only frames of train with his speed above the number, a plate of hours, a
number that is a sign's (a multiple of SIGN_STEP_KPH up to BRAIN_MAX_KPH) and was not ended, and a known hour outside those
hours. A speed under the number has another reason, roadworks for one, and a copy would raise it. A speed within
SWAP_TOLERANCE_KPH of the number, on one such frame of the passage (the frames in a row with that number and plate), says it
holds then: such a plate has other hours, and the passage has no copy. The limits: a plate of other hours with none read,
driven outside them (7-17 at 19:00), gets a night answer that is wrong, a number stays until the next sign also where the
road was left, and the picture is of the day. The plate comes from the class the reader gives (vision.class_plate and
class_hours: maximum_speed_hours:<number>[:<from>-<to>], a sign with its plate in one box), so with a classifier without that
class there is no copy at all: plate is unknown on every frame, and the export says so (plates_in_train, hours_in_train).

A plate for wet roads has no copy. Whether it holds the network sees in the picture, and the picture of a copy is of a dry
road: the number as its answer would teach it to slow down on a dry one. So it learns only from the plate passed on a wet road
and on a dry one, with his speed of each. The plate comes from the class the reader gives (vision.class_plate:
maximum_speed_wet:<number>, a sign with its plate in one box), so with a classifier without that class it is unknown on every
frame, and the export says so (wet_in_train).

The map turned off (without_map, epoch_drives), only for a brain that learns the map's limit (map_limit). On the car the
map can go at any place: across a border with no map downloaded, without GPS, in a tunnel. In the drives it is missing
where the map has no limit (car parks, small roads), so a motorway without the map is hardly ever seen. So every epoch
each drive goes with no map on one stretch of it, between two of its frames taken at random (a third of the drive on
average, another stretch every epoch): the same roads with the map and without it, and the moments it goes and comes
back. A measure has the real map, but brain_train's validation_no_map and test_no_map, with no map on any frame: what
such a brain says when the map is gone.

The numbers swapped (swap_passages, swapped). On a few drives the picture tells the road and a road seen in training tells its
speed, so the network has no reason to read the sign: the second run said 50 past a 60, and took no notice of the signs. So
every epoch half of the passages (the frames in a row with one number) whose answers all stay within SWAP_TOLERANCE_KPH of the
number go with that number changed to the other of its family (SWAPS), and those answers
move by the same difference: the same place with two limits, and only the sign tells which. A family is numbers the
same kind of road can have, so that no scene turns absurd. Only answers of train count, and a passage with a block in it stays: a person
said the speed there. A passage with an answer off the number stays as it is: the sign was wrong there, or he drove another
speed, and that too is for the brain to learn. A frame with no number in force keeps its answer, since the road alone says
it there, and an end read keeps the answer after it. Besides the number, the single readings equal to it change, on the
frames of the passage, and so does the map's limit where it says that number (map_limit, of a brain trained with it): a
map left at 50 beside a sign moved to 60 would be a disagreement made here, always settled for the sign. A map that says
another number, or none, stays. Nothing of this reaches a measure, but brain_train's test_swapped and validation_swapped,
which ask exactly this of their frames: of a brain with the map, the sign and the map that agreed with it changed together.

What the training refuses (check_drives), so that nothing goes wrong without a word: a drive not read or read by another
reader than the car's today, since an unread drive looks like a drive with no sign and then "no reading" is learned as a
speed; a drive read before the boxes of its signs were kept (boxes_read), whose sign_boxes would say "no sign" on every
frame; for a brain given the boxes of every sign read, a drive read before those of the signs of another road were kept
(other_boxes_read); a drive with no frame; at RATE_HZ, a drive without the brain's pictures.
"""
from __future__ import annotations

import bisect
import hashlib
import importlib.util
import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np

from nnslr_tools import drive_logs, drive_review, interventions
from nnslr_tools.drive_extract import GAP_SECONDS
from nnslr_tools.gps import frame_country, load_positions
from nnslr_tools.media import FRAME_SIZE
from nnslr_tools.road_type_data import FRAMES_RELATIVE, frame_cells, frame_path
from nnslr_tools.road_types import ROAD_TYPES, load_road_types
from nnslr_tools.road_type_signs import (SEGMENT_SECONDS, STEPS_PER_SECOND, VIDEO_FPS, VIDEO_STEP, fingerprint, load_signs,
                                         load_vision, package_path, picture_path, pictures_ready)
from nnslr_tools.speed_review import (EVENT_KINDS, FIRST_ROAD_KINDS, JUNCTION_PASSED, NS, dashcam_drive, db_path, driver_speed, engaged_series,
                                      machine_held)

# The brain's own table, never taken from Speed review: a class a km/h since 8 Nov 2026 (5 km/h before).
BRAIN_STEP_KPH = 1
BRAIN_MAX_KPH = 200
SIGN_STEP_KPH = 5  # a sign's number is a multiple of it: what a night copy can answer
SPEED_CLASSES = BRAIN_MAX_KPH // BRAIN_STEP_KPH

SPLIT_RELATIVE = Path('splits') / 'speed-brain-split.json'
SPLIT_FRAMES_RELATIVE = Path('splits') / 'speed-brain-frames.json'
EDGE_SECONDS = 2
# Around the taps of a crossing (speed_review.EVENT_KINDS) only this much is out of the loss: a crossing lasts a few
# seconds, and with EDGE_SECONDS a mark of 4 s would teach nothing (#112, 17 Nov 2026).
EVENT_EDGE_SECONDS = 0.5
SITE_MARGIN_S = 60
READ_COMMAND = 'nnslr road-type-signs --labelled'
NO_SPEED, STOPPED, BLOCKED_OUT, BOUNDARY, NO_FRAME, CRUISE, NO_TYPE, OUTSIDE_REVIEW = range(1, 9)
OUT_REASONS = {NO_SPEED: 'no_speed', STOPPED: 'stopped', BLOCKED_OUT: 'left_out', BOUNDARY: 'boundary', NO_FRAME: 'no_frame',
                CRUISE: 'cruise', NO_TYPE: 'no_road_type', OUTSIDE_REVIEW: 'outside_review'}
NO_LABELS = {'blocks': [], 'works': [], 'checked_ns': None, 'road': [], 'road_checked': {}}
HELD_OUT = ('test', 'validation')
NIGHT_FROM, NIGHT_TO = 22, 6
SWAPS = {30: 40, 40: 30, 50: 60, 60: 50, 70: 80, 80: 70, 100: 120, 120: 100}
SWAP_TOLERANCE_KPH = 5  # an answer this near the number says it: a driver never holds a number to the km/h
RATE_HZ = float(STEPS_PER_SECOND)  # the brain's steps a second since 7 Nov 2026: every reading of speedvisiond
# Of a brain with the limit ahead (7 to 11 Nov 2026): its metres output is the metres over this (contract
# output.metres_scale). No brain is trained with it since.
METRES_SCALE = 100.0
SPEED_GRID_SECONDS = 0.05  # vEgo to vision.SignDistance on this grid; the car gives it every carState, 100 a second
READING_SECONDS = VIDEO_STEP / VIDEO_FPS  # between two frames the reader read (road_type_signs)
# Whose road a sign is of (applicability_answers): the gold dataset's reviewed boxes, and how much of a reviewed box and
# of the box SignNet gave must overlap (intersection over union) for the two to be one sign. A reviewed frame is up to
# 2 frames of the video from the reading it goes to, and a person's box is drawn a little wider than SignNet's.
DATASET_RELATIVE = Path('annotations') / 'objects.jsonl'
APPLICABILITY_IOU = 0.3


def _load_brain_inputs(path: Path):
    """The car's brain_inputs.py (numpy only) as a module of its own."""
    spec = importlib.util.spec_from_file_location('comma_brain_inputs', path)
    if spec is None or spec.loader is None or not path.is_file():
        raise ValueError(f"no {path}: the car's file of the brain's inputs, in the clone of the branch speed-limits")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BRAIN_INPUTS_PATH = package_path() / 'brain_inputs.py'
BRAIN_INPUTS = _load_brain_inputs(BRAIN_INPUTS_PATH)
VISION = load_vision(package_path())
COUNTRIES = BRAIN_INPUTS.COUNTRIES
INPUT_SIZES = BRAIN_INPUTS.INPUT_SIZES
# Groups the car still makes that no brain learns from: engaged (openpilot on or off, 7 Nov 2026) only confused the
# network, his call the same night; pedals and speed (the gas, the brake and vEgo, 10 Nov 2026): the brain trained with
# them followed his speed on the road, his call that day. A brain built before keeps them: its groups are in its checkpoint
# and contract, and Models no longer lets one that takes the driver be chosen (model_roles.DRIVER_GROUPS).
# sign_distance (vision.SignDistance's metres, 12 Nov 2026): no metres worked out by a formula go into the brain, his call;
# it gets the boxes of the signs instead (sign_boxes). The brain of 11 Nov took it and can still be chosen in Models.
# country and hour (13 Nov 2026, #81): only the countries of his drives; country_iso and hour_tz take the whole world.
# sign_boxes (17 Nov 2026, #110): sign_slots gives the same signs one by one with their numbers.
LEFT_OUT = ('engaged', 'pedals', 'speed', 'sign_distance', 'country', 'hour', 'sign_boxes')
# Groups made for every drive and learned only by a brain asked for them (Train › Brain's switches, off unless turned on):
# map_limit, the map's limit the comma had (liveMapDataSP), Cristian's choice of 14 Nov 2026 (#85). The vision never read
# the map before: such a brain does, any other still does not.
OPTIONAL = ('map_limit',)
pack_inputs = BRAIN_INPUTS.pack_inputs
# The kinds of other sign a brain trained today learns (road_signs, two numbers a kind): all the car's file has.
ROAD_SIGN_KINDS = len(BRAIN_INPUTS.ROAD_SIGNS)


def brain_sizes(said: dict | None = None) -> dict:
    """The size of each group for one brain, as its checkpoint, its result.json or its contract's step says of it: a kind
    of other sign is only ever added at the end, and a brain keeps the first kinds it was trained with (road_sign_kinds;
    one that does not say was trained with those of before 16 Nov 2026, the car's ROAD_SIGN_KINDS). None: a brain of
    today. Every place that builds, loads, starts from, exports, checks or replays a brain takes its sizes from here,
    never from INPUT_SIZES, which is only the size of today's."""
    if said is None:
        return BRAIN_INPUTS.input_sizes()
    kinds = said.get('road_sign_kinds')
    return BRAIN_INPUTS.input_sizes(BRAIN_INPUTS.ROAD_SIGN_KINDS if kinds is None else kinds)


class FramesChanged(ValueError):
    """A drive of the frozen split whose frames are not the ones it was frozen on."""


def speed_class(kph):
    """The class of a speed in km/h, or of an array of them: rounded to the table's step, at most SPEED_CLASSES; -1 (no
    class) below one step, and for None or NaN."""
    if kph is None:
        return -1
    if np.ndim(kph) == 0:
        kph = float(kph)
        return int(min(max(round(kph / BRAIN_STEP_KPH), 1), SPEED_CLASSES)) - 1 if kph >= BRAIN_STEP_KPH else -1
    kph = np.asarray(kph, dtype=np.float64)
    found = np.clip(np.rint(np.nan_to_num(kph, nan=0.0) / BRAIN_STEP_KPH), 1, SPEED_CLASSES) - 1
    return np.where(kph >= BRAIN_STEP_KPH, found, -1).astype(np.int64)


def class_kph(index):
    """The km/h of a class, or of an array or a tensor of them."""
    return (index + 1) * BRAIN_STEP_KPH


# Why a scanned drive is not one the brain learns from (training_routes' left_out).
SUNNYPILOT_ON = 'sunnypilot was on (no dashcam drive)'


def _connect_read_only(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def read_labels(root: Path) -> dict[str, dict]:
    """{route: {'blocks', 'works', 'checked_ns', 'road', 'road_checked'}} of every drive with a block or a mark of Speed
    review (road: the marks of the kinds of road, each with its kind; road_checked: {kind: end_ns}). Read only: this
    database holds what only a person can write. A file of before 8 Nov 2026 has no blocks yet, nor kinds of road."""
    path = db_path(root)
    if not path.is_file():
        return {}
    connection = _connect_read_only(path)
    try:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        labels: dict[str, dict] = {}

        def drive(route: str) -> dict:
            return labels.setdefault(route, {'blocks': [], 'works': [], 'checked_ns': None, 'road': [], 'road_checked': {}})

        for table, key in (('speed_blocks', 'blocks'), ('speed_works', 'works'), ('speed_road', 'road')):
            if table in tables:
                for row in connection.execute(f'SELECT * FROM {table} ORDER BY route, start_ns'):
                    drive(row['route'])[key].append(dict(row))
        if 'speed_works_checked' in tables:
            for row in connection.execute('SELECT * FROM speed_works_checked'):
                drive(row['route'])['checked_ns'] = row['end_ns']
        if 'speed_road_checked' in tables:
            for row in connection.execute('SELECT * FROM speed_road_checked'):
                drive(row['route'])['road_checked'][row['kind']] = row['end_ns']
        return labels
    finally:
        connection.close()


def road_labels(root: Path) -> dict[str, str]:
    """{kind: label} of the kinds of road of Speed review in their order, read only. A file without them yet has the first
    ones (speed_review.FIRST_ROAD_KINDS)."""
    path = db_path(root)
    if path.is_file():
        connection = _connect_read_only(path)
        try:
            if connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'speed_road_kinds'").fetchone():
                return {row['kind']: row['label'] for row in
                        connection.execute('SELECT kind, label FROM speed_road_kinds ORDER BY position, kind')}
        finally:
            connection.close()
    return dict(FIRST_ROAD_KINDS)


def road_kinds(root: Path) -> tuple[str, ...]:
    """The kinds of road of Speed review in their order: the columns of road_answers."""
    return tuple(road_labels(root))


def _dashcam_spans(root: Path, left_out: dict | None = None, *, assisted: set[str] | None = None) -> dict[str, tuple[int, int]]:
    """{route: (t0_ns, end_ns)} of every dashcam drive (speed_review.dashcam_drive) with a finished scan (its start and its
    end on the comma's clock, in drive_review.sqlite, read only) and its frames (derived/frames). left_out, when given,
    gets SUNNYPILOT_ON for each scanned drive that is no dashcam drive, by route."""
    path = drive_review.db_path(root)
    if not path.is_file():
        return {}
    connection = _connect_read_only(path)
    try:
        rows = connection.execute("SELECT route, summary FROM scans WHERE state='done'").fetchall()
    finally:
        connection.close()
    found = {}
    for row in rows:
        try:
            summary = json.loads(row['summary']) if row['summary'] else None
        except ValueError:
            summary = None
        span = summary.get('span_ns') if isinstance(summary, dict) else None
        if summary is None or summary.get('t0_ns') is None or not span or span[-1] is None:
            continue
        if not dashcam_drive(summary):
            if left_out is not None:
                left_out[row['route']] = SUNNYPILOT_ON
            if assisted is not None and interventions.review_scope(summary) == 'eligible':
                assisted.add(row['route'])
            continue
        if any((Path(root) / FRAMES_RELATIVE / row['route']).glob('*/frames.jsonl')):
            found[row['route']] = (summary['t0_ns'], span[-1])
    return found


def _training_sources(root: Path, left_out: dict):
    """Whole dashcam drives and only selected intervals of assisted drives with frames."""
    assisted = set()
    dashcam = _dashcam_spans(root, left_out, assisted=assisted)
    reviews = {}
    if db_path(root).is_file():
        db = _connect_read_only(db_path(root))
        try:
            reviews = {route: clips for route, clips in interventions.approved(db).items()
                       if route in assisted and any((Path(root) / FRAMES_RELATIVE / route).glob('*/frames.jsonl'))}
        finally:
            db.close()
        for route in reviews:
            del left_out[route]
    return dashcam, reviews


def training_routes(root: Path, left_out: dict | None = None) -> list[str]:
    dashcam, reviews = _training_sources(root, left_out if left_out is not None else {})
    return sorted(dashcam.keys() | reviews.keys())


def training_counts(root: Path) -> dict:
    """Whole drives and selected intervention time before applying frame availability and the frozen split."""
    left_out: dict[str, str] = {}
    spans, reviews = _training_sources(root, left_out)
    clips = [clip for items in reviews.values() for clip in items]
    return {'drives': len(spans), 'hours': round(sum(end - start for start, end in spans.values()) / NS / 3600, 2),
            'sunnypilot_on': sum(reason == SUNNYPILOT_ON for reason in left_out.values()),
            **({'interventions': len(clips), 'intervention_drives': len(reviews),
                'intervention_seconds': sum(clip['end_ns'] - clip['start_ns'] for clip in clips) / NS} if clips else {})}


def training_counts_text(counts: dict) -> str:
    """training_counts for a log: the dashcam drives and their hours, the drives with sunnypilot on left out."""
    return (f"Dashcam drives: {counts['drives']}, {counts['hours']:.1f} h; {counts['sunnypilot_on']} "
             f"drive{'' if counts['sunnypilot_on'] == 1 else 's'} with sunnypilot on, left out whole."
             + (f" Selected interventions: {counts['interventions']} ({counts['intervention_seconds']:.0f} s)."
                if counts.get('interventions') else ''))


def speed_answers(ns: np.ndarray, driver_kph: list, blocks: list[dict],
                  held: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(class per step, -1 without an answer; why a step is out of the loss, 0 when it is in) at the times ns, given the
    driver's speed at each (speed_review.driver_speed, whole km/h or None), the blocks of the drive and where a machine
    held the speed (speed_review.machine_held; None: nowhere)."""
    ns = np.asarray(ns, dtype=np.int64)
    answer = np.array([-1 if kph is None else kph for kph in driver_kph], dtype=np.int64).reshape(len(ns))
    out = np.where(answer < 0, NO_SPEED, 0)
    if held is not None:
        machine = np.asarray(held, dtype=bool) & (out == 0)
        out[machine], answer[machine] = CRUISE, -1
    known = ns >= 0
    ordered = sorted(blocks, key=lambda block: block['start_ns'])
    for block in ordered:
        inside = known & (ns >= block['start_ns']) & (ns < block['end_ns'])
        if block['kph'] is None:
            out[inside], answer[inside] = BLOCKED_OUT, -1
        else:
            out[inside], answer[inside] = 0, block['kph']
    out[(out == 0) & (answer < 1)] = STOPPED
    # What an edge separates: the answer of the last step before it and of the first at or after it, None when out.
    value = np.where(np.isin(out, (0, STOPPED)), answer, -1)
    steps = np.flatnonzero(known)
    steps = steps[np.argsort(ns[steps], kind='stable')]
    times = ns[steps]
    for edge in sorted({block[key] for block in ordered for key in ('start_ns', 'end_ns')}):
        at = int(np.searchsorted(times, edge, side='left'))
        if at == 0 or at == len(times) or value[steps[at - 1]] == value[steps[at]]:
            continue
        near = known & (np.abs(ns - edge) < EDGE_SECONDS * NS) & (out == 0)
        out[near] = BOUNDARY
    classes = speed_class(answer)
    classes[out != 0] = -1
    return classes, out


def edge_seconds(kind: str | None) -> float:
    """The seconds around a tap of a mark of that kind (None: the roadworks) left out of the loss."""
    if kind == JUNCTION_PASSED:
        return 0.0  # One tap defines the start of a one-second pulse; no separate end tap to blur.
    return EVENT_EDGE_SECONDS if kind in EVENT_KINDS else EDGE_SECONDS


def works_answers(ns: np.ndarray, works: list[dict], checked_ns: int | None,
                  edge_s: float = EDGE_SECONDS) -> tuple[np.ndarray, np.ndarray]:
    """(target, weight) float32 per frame at the times ns, out within edge_s of each tap: see the module's text."""
    target = np.zeros(len(ns), dtype=np.float32)
    weight = np.zeros(len(ns), dtype=np.float32)
    if checked_ns is not None:
        weight[ns < checked_ns] = 1
    edges = []
    for mark in works:
        edges.append(mark['start_ns'])
        if mark['end_ns'] is None:
            weight[ns >= mark['start_ns']] = 0
            continue
        edges.append(mark['end_ns'])
        inside = (ns >= mark['start_ns']) & (ns < mark['end_ns'])
        target[inside] = 1
        weight[inside] = 1
    for edge in edges:
        weight[np.abs(ns - edge) < int(round(edge_s * NS))] = 0
    return target, weight


def type_answers(root: Path, route: str, frames: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """(class of road_types.ROAD_TYPES per frame, -1 without one; a person set it there) at the frames of a drive, from
    load_road_types: see the module's text. A reading takes the type of the 1 Hz frame of its second."""
    types = {line['frame_key']: line for line in load_road_types(root, route)}
    found = np.full(len(frames), -1, dtype=np.int64)
    person = np.zeros(len(frames), dtype=bool)
    for at, frame in enumerate(frames):
        line = types.get(f"{frame['segment']}/{frame['index']}")
        if line is not None and line.get('road_type') in ROAD_TYPES:
            found[at] = ROAD_TYPES.index(line['road_type'])
            person[at] = line.get('reviewed') is True
    return found, person


def road_answers(ns: np.ndarray, road: list[dict], checked: dict[str, int], kinds: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """(target, weight) float32 (frames, kinds) at the times ns: works_answers of each kind, from its marks and its own
    "checked to here". A mark of a kind not in kinds is not read."""
    target = np.zeros((len(ns), len(kinds)), dtype=np.float32)
    weight = np.zeros((len(ns), len(kinds)), dtype=np.float32)
    for column, kind in enumerate(kinds):
        target[:, column], weight[:, column] = works_answers(ns, [mark for mark in road if mark['kind'] == kind],
                                                             checked.get(kind), edge_seconds(kind))
    return target, weight


def drive_frames(root: Path, route: str, merged: dict) -> list[dict]:
    """The 1 Hz frames of a drive in drive order: key, segment, index, seconds (from the start of the drive), decoded (the
    frame of the segment's video), ns (the exposure start; None when the encode index lacks it), latitude, longitude,
    image, present."""
    index = drive_logs.frame_index(merged)
    positions = load_positions(root, route)
    frames = []
    for path in sorted((Path(root) / FRAMES_RELATIVE / route).glob('*/frames.jsonl')):
        for text in path.read_text(encoding='utf-8').splitlines():
            if not text.strip():
                continue
            row = json.loads(text)
            segment, second = row['segment_index'], row['output_index']
            key = f'{segment}/{second}'
            image = frame_path(root, route, segment, second)
            gps = positions.get(key, {})
            frames.append({'route': route, 'key': key, 'segment': segment, 'index': second,
                           'seconds': float(segment * SEGMENT_SECONDS + second), 'decoded': row['decoded_frame_index'],
                           'ns': drive_logs.frame_time(index, segment, row['decoded_frame_index']),
                           'latitude': gps.get('latitude'), 'longitude': gps.get('longitude'), 'image': str(image),
                           'present': image.is_file()})
    frames.sort(key=lambda frame: (frame['segment'], frame['index']))
    return frames


def _exposures(merged: dict) -> dict[int, dict[int, int]]:
    """{segment: {decoded frame: exposure start}} of the encode index, as drive_logs.frame_time reads it."""
    found = {}
    for _first, segment, sof, ids in drive_logs.frame_index(merged):
        times = found.setdefault(segment, {})
        for decoded, t in zip(ids, sof):
            times.setdefault(decoded, t)
    return found


def brain_frames(root: Path, frames: list[dict], partitions: list[str], cells: list, merged: dict,
                 record: dict | None) -> tuple[list[dict], list[str], list]:
    """The frames at RATE_HZ from the 1 Hz ones: each 1 Hz frame and the STEPS_PER_SECOND - 1 readings after it, with its
    partition and area; step (0 for the 1 Hz frame), picture (the row of the segment's brain pictures) and present (that
    picture is there)."""
    exposures, counts = _exposures(merged), (record or {}).get('pictures') or {}
    files: dict[int, bool] = {}
    found, parts, places = [], [], []
    for frame, partition, cell in zip(frames, partitions, cells):
        segment = frame['segment']
        if frame['decoded'] % VIDEO_STEP:
            raise ValueError(f"{frame['route']} {frame['key']}: a 1 Hz frame off the readings ({frame['decoded']})")
        if segment not in files:
            files[segment] = picture_path(root, frame['route'], segment).is_file()
        for step in range(STEPS_PER_SECOND):
            decoded = frame['decoded'] + step * VIDEO_STEP
            row = decoded // VIDEO_STEP
            found.append({**frame, 'key': f'{segment}/{decoded / VIDEO_FPS:g}', 'decoded': decoded, 'step': step,
                          'seconds': segment * SEGMENT_SECONDS + decoded / VIDEO_FPS,
                          'ns': exposures.get(segment, {}).get(decoded), 'picture': row,
                          'present': files[segment] and row < int(counts.get(str(segment)) or 0)})
            parts.append(partition)
            places.append(cell)
    return found, parts, places


def read_split(root: Path) -> dict:
    """The frozen split with the frame keys of its drives."""
    split = json.loads((Path(root) / SPLIT_RELATIVE).read_text(encoding='utf-8'))
    frames = json.loads((Path(root) / SPLIT_FRAMES_RELATIVE).read_text(encoding='utf-8'))
    if frames['split_sha256'] != split['sha256']:
        raise ValueError('the frames of the split are not the ones it was frozen on')
    return {**split, 'frame_keys': frames['frames']}


def _cell_partition(cell: tuple[int, int] | None, cells: dict[str, str]) -> str:
    """The partition of an area the way a drive after the freeze takes it."""
    if cell is None:
        return 'buffer'
    found = cells.get(f'{cell[0]},{cell[1]}')
    if found is not None:
        return found
    around = (cells.get(f'{cell[0] + a},{cell[1] + b}') for a in (-1, 0, 1) for b in (-1, 0, 1))
    return 'buffer' if any(name in HELD_OUT for name in around) else 'train'


def frame_partitions(route: str, frames: list[dict], split: dict) -> list[str]:
    """The partition of each frame: see the module's text."""
    frozen = split['partitions'].get(route)
    if frozen is None:
        return [_cell_partition(cell, split['cells']) for cell in frame_cells(frames)]
    by_key = dict(zip(split['frame_keys'][route], frozen))
    missing = [frame['key'] for frame in frames if frame['key'] not in by_key]
    if missing or len(by_key) != len(frames):
        raise FramesChanged(f'{route}: the frames changed since the split was frozen ({len(frames)} now, {len(by_key)} then)')
    return [by_key[frame['key']] for frame in frames]


def _last_at(points: list, ns: np.ndarray) -> list:
    """The value of a step series at each time: its last point at or before it, None before the first."""
    times = [point[0] for point in points]
    found = []
    for t in ns:
        at = bisect.bisect_right(times, int(t)) - 1
        found.append(points[at][1] if at >= 0 else None)
    return found


def _pressed(points: list, ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(pressed at some moment of the last second, known) of a step series of booleans at each time."""
    times = [point[0] for point in points]
    pressed = np.zeros(len(ns), dtype=np.float32)
    known = np.zeros(len(ns), dtype=np.float32)
    for row, t in enumerate(ns):
        last = bisect.bisect_right(times, int(t)) - 1
        first = max(bisect.bisect_right(times, int(t) - NS) - 1, 0)
        values = [points[at][1] for at in range(first, last + 1)]
        known[row] = float(any(value is not None for value in values))
        pressed[row] = float(any(value is True for value in values))
    return pressed, known


def engaged_inputs(series: dict, ns: np.ndarray) -> np.ndarray:
    """The engaged group (frames, size): the car's EngagedInputs given the changes of gas, brake and sd_enabled in their
    order, the pedals before openpilot at the same moment as on the car, and asked at each frame. Unknown at a frame with no
    time."""
    events = sorted([(t, 0, name, value) for name in ('gas', 'brake') for t, value in series.get(name) or []] +
                    [(t, 1, 'enabled', value) for t, value in series.get('sd_enabled') or []], key=lambda event: event[:2])
    engaged, pedals = BRAIN_INPUTS.EngagedInputs(), {'gas': False, 'brake': False}
    rows = np.zeros((len(ns), INPUT_SIZES['engaged']), dtype=np.float32)
    at = 0
    for row in sorted(np.flatnonzero(ns >= 0), key=lambda row: ns[row]):
        while at < len(events) and events[at][0] <= ns[row]:
            t, _, name, value = events[at]
            if name == 'enabled':
                engaged.add_enabled(t / NS, value is True)
            else:
                pedals[name] = value is True
                engaged.add_pedals(t / NS, pedals['gas'], pedals['brake'])
            at += 1
        rows[row] = engaged.row(ns[row] / NS)
    return rows


MOTION_CAR = ('blinker_l', 'blinker_r', 'steer', 'yaw_car')


def motion_inputs(series: dict, ns: np.ndarray) -> np.ndarray:
    """The motion group (frames, size): the car's MotionInputs given the changes of the turn signals, the steering wheel
    and the yaw rates in their order, and the values the log still holds again at each frame (the log keeps a change only,
    the car hears every message; where carState stops, its last message is GAP_SECONDS before the None). Unknown at a
    frame with no time."""
    events = sorted([(t, name, value) for name in (*MOTION_CAR, 'yaw_dev') for t, value in series.get(name) or []],
                    key=lambda event: event[0])
    motion = BRAIN_INPUTS.MotionInputs()
    held = dict.fromkeys((*MOTION_CAR, 'yaw_dev'))

    def give(t: float, car: bool, device: bool) -> None:
        if car and held['steer'] is not None:
            motion.add_car_state(t, held['steer'], held['blinker_l'] is True, held['blinker_r'] is True,
                                 math.radians(held['yaw_car'] or 0.0))
        if device and held['yaw_dev'] is not None:
            motion.add_device_motion(t, -math.radians(held['yaw_dev']), True)

    rows = np.zeros((len(ns), INPUT_SIZES['motion']), dtype=np.float32)
    at = 0
    for row in sorted(np.flatnonzero(ns >= 0), key=lambda row: ns[row]):
        while at < len(events) and events[at][0] <= ns[row]:
            t, name, value = events[at]
            held[name] = value
            if value is None and name in MOTION_CAR:  # drive_extract's None: GAP_SECONDS after the last carState
                motion.car_at = min(motion.car_at, t / NS - GAP_SECONDS['carState'])
            give(t / NS, name in MOTION_CAR, name == 'yaw_dev')
            at += 1
        give(ns[row] / NS, True, True)
        rows[row] = motion.row(ns[row] / NS)
    return rows


def standstill_inputs(series: dict, ns: np.ndarray) -> np.ndarray:
    """The standstill group (frames, size): the car's StandstillInputs given carState.standstill as the log holds it,
    its changes in their order and the value held given again at each frame, the latest at or before it (the car hears
    every carState). Where the log says carState stopped (drive_extract's None, GAP_SECONDS after its last message) the
    last message goes back there, so the frames STANDSTILL_SECONDS after it are unknown, as on the car. Unknown, never
    "moving", on a drive whose logs were read before the series was kept, and at a frame with no time."""
    points = series.get('standstill') or []
    stand = BRAIN_INPUTS.StandstillInputs()
    rows = np.zeros((len(ns), INPUT_SIZES['standstill']), dtype=np.float32)
    at, held = 0, None
    for row in sorted(np.flatnonzero(ns >= 0), key=lambda row: ns[row]):
        while at < len(points) and points[at][0] <= ns[row]:
            t, held = points[at]
            if held is None:
                stand.lost(t / NS - GAP_SECONDS['carState'])
            else:
                stand.add(t / NS, held is True)
            at += 1
        if held is not None:
            stand.add(ns[row] / NS, held is True)
        rows[row] = stand.row(ns[row] / NS)
    return rows


class _SpeedFeed:
    """vEgo (a step series [t_ns, km/h]) to a vision.SignDistance on a grid of SPEED_GRID_SECONDS from its first point."""

    def __init__(self, points: list):
        self.points, self.at = points, 0
        self.t = int(points[0][0]) if points else None

    def to(self, distance, until_ns: int) -> None:
        step = int(SPEED_GRID_SECONDS * NS)
        while self.t is not None and self.t <= until_ns:
            while self.at + 1 < len(self.points) and self.points[self.at + 1][0] <= self.t:
                self.at += 1
            kph = self.points[self.at][1]
            if kph is not None:
                distance.add_speed(self.t / NS, kph / 3.6)
            self.t += step


def sign_distance_inputs(ns: np.ndarray, merged: dict, readings: list | None, boxes: list | None) -> np.ndarray:
    """The sign_distance group (frames, size): see the module's text. Readings [[seconds, [[class, confidence], ...]], ...]
    and their boxes in the same order; at a frame with no time, or with no boxes, unknown."""
    rows = np.zeros((len(ns), INPUT_SIZES['sign_distance']), dtype=np.float32)
    if not readings or boxes is None or len(boxes) != len(readings):
        return rows
    exposures, seen = _exposures(merged), {}
    for (seconds, read), places in zip(readings, boxes):
        segment = int(seconds // SEGMENT_SECONDS)
        at = exposures.get(segment, {}).get(int(round((seconds - segment * SEGMENT_SECONDS) * VIDEO_FPS)))
        if at is not None:
            seen[int(at)] = [{'class': name, 'confidence': confidence, 'box': tuple(box)}
                             for (name, confidence), box in zip(read, places)]
    asked: dict[int, list[int]] = {}
    for row in np.flatnonzero(ns >= 0):
        asked.setdefault(int(ns[row]), []).append(int(row))
    distance = VISION.SignDistance(VISION.FOCAL_LENGTHS.get(FRAME_SIZE, 0.0))
    speeds = _SpeedFeed(sorted((merged.get('series') or {}).get('v_ego') or [], key=lambda point: point[0]))
    for t in sorted(set(seen) | set(asked)):
        speeds.to(distance, t)
        metres = distance.update(t / NS, seen.get(t, []), None)
        for row in asked.get(t, ()):
            rows[row] = BRAIN_INPUTS.sign_distance_row(metres)
    return rows


def _box_memory(group: str):
    """The car's own BoxInputs of a group of boxes: sign_boxes (sign_box_channel) or light_boxes (light_box_channel); or
    its SlotInputs for sign_slots."""
    if group == 'sign_slots':
        return BRAIN_INPUTS.SlotInputs(VISION)
    if group == 'light_boxes':
        return BRAIN_INPUTS.BoxInputs(VISION, len(BRAIN_INPUTS.LIGHTS), BRAIN_INPUTS.light_box_channel)
    return BRAIN_INPUTS.BoxInputs(VISION, BRAIN_INPUTS.SIGN_BOX_CHANNELS, BRAIN_INPUTS.sign_box_channel(VISION))


def box_inputs(seconds: np.ndarray, readings: list | None, boxes: list | None, group: str = 'sign_boxes') -> np.ndarray:
    """The sign_boxes, sign_slots or light_boxes group (frames, size) by the car's own BoxInputs or SlotInputs: see the module's text. Readings [[seconds, [[class,
    confidence], ...]], ...] and their boxes in the same order (x1, y1, x2, y2 in the pixels of FRAME_SIZE), each given at
    its time as brain.BrainReader.add_signs gives a frame's; a frame the record has no reading at is given as a reading
    with no sign. None (the drive was not read, or before the boxes were kept): zeros."""
    rows = np.zeros((len(seconds), INPUT_SIZES[group]), dtype=np.float32)
    if not readings or boxes is None or len(boxes) != len(readings):
        return rows
    ordered = sorted(zip(readings, boxes), key=lambda item: item[0][0])
    memory = _box_memory(group)
    width, height = FRAME_SIZE
    pointer = 0
    for row, second in enumerate(seconds):
        last = None
        while pointer < len(ordered) and ordered[pointer][0][0] <= second:
            (last, read), places = ordered[pointer]
            memory.add(last, [(name, confidence, box) for (name, confidence), box in zip(read, places)], width, height)
            pointer += 1
        if last is None or second - last >= READING_SECONDS / 2:  # this frame's own reading is not in the record: no sign
            memory.add(second, [], width, height)
        rows[row] = memory.row(second)
    return rows


def _signs_read(record: dict | None) -> dict[float, list[tuple]]:
    """{seconds: [(class, confidence, box, given to another road), ...]} of every reading of a record with a sign: the
    signs taken and, after them, those the applicability network gave to another road ('other_road', 'other_boxes'). A
    list without its boxes (a record of before they were kept) gives nothing."""
    found: dict[float, list[tuple]] = {}
    for key, places_key, other in (('readings', 'boxes', False), ('other_road', 'other_boxes', True)):
        readings, places = (record or {}).get(key) or [], (record or {}).get(places_key)
        if places is None or len(places) != len(readings):
            continue
        for (seconds, read), boxes in zip(readings, places):
            found.setdefault(round(float(seconds), 3), []).extend(
                (name, confidence, tuple(box), other) for (name, confidence), box in zip(read, boxes))
    return found


def all_readings(record: dict | None) -> tuple[list | None, list | None]:
    """(readings, their boxes) of a drive's record with every sign read sure enough, those the applicability network gave
    to another road too: what sign_boxes is made from for a brain that learns whose road a sign is of
    (brain.BrainReader.add_signs' seen on the car). The record's own readings and boxes for a drive read before the boxes
    of the signs of another road were kept (other_boxes_read: check_drives refuses it), or not read at all."""
    if not record or record.get('boxes') is None or 'other_boxes' not in record:
        return (record or {}).get('readings'), (record or {}).get('boxes')
    signs = _signs_read(record)
    return ([[seconds, [[name, confidence] for name, confidence, _box, _other in signs[seconds]]] for seconds in sorted(signs)],
            [[list(box) for _name, _confidence, box, _other in signs[seconds]] for seconds in sorted(signs)])


def _speed_slots(signs: list[tuple]) -> dict[int, tuple]:
    """{slot: (box, given to another road)} of the speed signs of one reading [(class, confidence, box, given to another
    road), ...]: the slots of sign_slots by the car's own rule (brain_inputs.SlotInputs.chosen), those with a speed sign or
    the end of a limit in them (the first channel of sign_box_channel)."""
    channel, (width, height) = BRAIN_INPUTS.sign_box_channel(VISION), FRAME_SIZE
    chosen = BRAIN_INPUTS.SlotInputs(VISION).chosen([(name, confidence, box) for name, confidence, box, _other in signs],
                                                   width, height)
    return {slot: (place, signs[at][3]) for slot, (at, place) in enumerate(chosen) if channel(signs[at][0]) == 0}


def _overlap(a: tuple, b: tuple) -> float:
    """Intersection over union of two boxes (x1, y1, x2, y2)."""
    inside = max(min(a[2], b[2]) - max(a[0], b[0]), 0.0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0.0)
    both = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inside
    return inside / both if both > 0 else 0.0


_REVIEWED: dict = {}


def reviewed_roads(root: Path) -> dict[str, list[tuple]]:
    """{route: [(segment, decoded frame of its video, box in the pixels of FRAME_SIZE, of another road), ...]} of the
    reviewed speed signs of the gold dataset (DATASET_RELATIVE): the boxes given to our road or to another, as the
    applicability network learns them (context_experiment.ownership_target: its families, and a box on a vehicle is of
    another road). Unresolved has no label and is not here. Read again only when the file changed."""
    path = Path(root) / DATASET_RELATIVE
    try:
        stamp = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    except OSError:
        return {}
    if _REVIEWED.get('stamp') != stamp:
        from nnslr_tools.context_experiment import ownership_target
        found: dict[str, list[tuple]] = {}
        with path.open(encoding='utf-8') as lines:
            for line in lines:
                if not line.strip():
                    continue
                row = json.loads(line)
                box, road = row.get('bbox_xyxy'), ownership_target(row)
                segment, decoded = row.get('segment_index'), row.get('decoded_frame_index')
                if row.get('review_state') not in ('accepted', 'corrected') or road not in ('own_road', 'other_road') \
                        or not isinstance(box, list) or len(box) != 4 or not isinstance(segment, int) \
                        or not isinstance(decoded, int):
                    continue
                across = FRAME_SIZE[0] / (row.get('width') or FRAME_SIZE[0])
                down = FRAME_SIZE[1] / (row.get('height') or FRAME_SIZE[1])
                found.setdefault(row.get('route_id'), []).append(
                    (segment, decoded, (box[0] * across, box[1] * down, box[2] * across, box[3] * down), road == 'other_road'))
        _REVIEWED.update(stamp=stamp, found=found)
    return _REVIEWED['found']


def applicability_answers(root: Path, route: str, frames: list[dict], record: dict | None) -> dict:
    """Whose road the speed sign of each slot of sign_slots is of, at a drive's frames: {'target' (frames, SIGN_SLOTS)
    float32, 1 of another road and 0 of ours; 'weight', 1 where a reviewed box says it, 0 elsewhere; 'reviewed', the
    reviewed boxes of the drive with a label; 'matched', the slots they answered}: see the module's text. Nothing is answered on
    a drive not read, or read before the boxes of the signs of another road were kept."""
    shape = (len(frames), BRAIN_INPUTS.SIGN_SLOTS)
    target, weight = (np.zeros(shape, dtype=np.float32) for _ in range(2))
    reviewed = reviewed_roads(root).get(route, [])
    found = {'target': target, 'weight': weight, 'reviewed': len(reviewed), 'matched': 0}
    if not reviewed or not record or record.get('boxes') is None or 'other_boxes' not in record:
        return found
    rows = {(frame['segment'], frame['decoded']): row for row, frame in enumerate(frames) if 'decoded' in frame}
    # The reading nearest to each reviewed frame; of two reviewed frames at one reading, the nearer one's boxes. The
    # last two frames of a segment are nearest to the first reading of the next one.
    near: dict[tuple, tuple] = {}
    for segment, decoded, box, another in reviewed:
        reading = int(round(decoded / VIDEO_STEP)) * VIDEO_STEP
        away, frame = abs(decoded - reading), (segment, decoded)
        if reading >= SEGMENT_SECONDS * VIDEO_FPS:
            segment, reading = segment + 1, reading - SEGMENT_SECONDS * VIDEO_FPS
        nearest, at, boxes = near.get((segment, reading), (math.inf, None, []))
        if at is None or (away, frame) < (nearest, at):
            near[segment, reading] = (away, frame, [(box, another)])
        elif frame == at:
            boxes.append((box, another))
    signs = _signs_read(record)
    for (segment, reading), (_away, _at, boxes) in near.items():
        row = rows.get((segment, reading))
        if row is None:
            continue
        seen = signs.get(round(segment * SEGMENT_SECONDS + reading / VIDEO_FPS, 3), [])
        for slot, (place, _given_away) in _speed_slots(seen).items():
            overlap, another = max((_overlap(place, box), another) for box, another in boxes)
            if overlap >= APPLICABILITY_IOU:
                target[row, slot], weight[row, slot] = another, 1.0
    found['matched'] = int(weight.sum())
    return found


def sign_inputs(seconds: np.ndarray, readings: list | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The signs, plate, plate_hours and plate_wet groups (frames, size) from the sure readings [[seconds, [[class, confidence], ...]], ...] of a
    drive, by the car's own file. Only readings at or before the frame count; None: the drive was not read, all unknown."""
    signs = np.zeros((len(seconds), INPUT_SIZES['signs']), dtype=np.float32)
    plates = np.zeros((len(seconds), INPUT_SIZES['plate']), dtype=np.float32)
    hours = np.zeros((len(seconds), INPUT_SIZES['plate_hours']), dtype=np.float32)
    wet = np.zeros((len(seconds), INPUT_SIZES['plate_wet']), dtype=np.float32)
    ordered = sorted(readings or [], key=lambda item: item[0])
    memory, pointer = BRAIN_INPUTS.SignInputs(VISION), 0
    for row, second in enumerate(seconds):
        while pointer < len(ordered) and ordered[pointer][0] <= second:
            now, read = ordered[pointer]
            memory.add(now, [(name, confidence, VISION.class_plate(name), VISION.class_hours(name))
                             for name, confidence in read])
            pointer += 1
        signs[row], plates[row], hours[row] = memory.features(second), memory.plate_row(), memory.plate_hours_row()
        wet[row] = memory.plate_wet_row()
    return signs, plates, hours, wet


def road_sign_inputs(seconds: np.ndarray, readings: list | None) -> np.ndarray:
    """The road_signs group (frames, size): every other sign of the sure readings, by the car's own SignInputs as on the
    car. Only readings at or before the frame count; None: the drive was not read, all unknown."""
    rows = np.zeros((len(seconds), INPUT_SIZES['road_signs']), dtype=np.float32)
    ordered = sorted(readings or [], key=lambda item: item[0])
    memory, pointer = BRAIN_INPUTS.SignInputs(VISION), 0
    for row, second in enumerate(seconds):
        while pointer < len(ordered) and ordered[pointer][0] <= second:
            now, read = ordered[pointer]
            memory.add(now, [(name, confidence) for name, confidence in read])
            pointer += 1
        rows[row] = memory.road_signs_row(second)
    return rows


def countries_so_far(gps: list, ns: np.ndarray, root: Path | None) -> list[str | None]:
    """The country at each time as the car has it: that of the last fix at or before it [t_ns, latitude, longitude,
    unix_ms], none before the first."""
    times, of_fix, found = [row[0] for row in gps], {}, []
    for t in ns:
        at = bisect.bisect_right(times, int(t)) - 1
        if at >= 0 and at not in of_fix:
            of_fix[at] = frame_country(gps[at][1], gps[at][2], root)
        found.append(of_fix.get(at))
    return found


def positions_so_far(gps: list, ns: np.ndarray) -> list[tuple[float, float] | None]:
    """Latitude and longitude at each time as the car has them: those of the last fix at or before it [t_ns, latitude,
    longitude, unix_ms], none before the first (the time zone of hour_tz)."""
    times, found = [row[0] for row in gps], []
    for t in ns:
        at = bisect.bisect_right(times, int(t)) - 1
        found.append((gps[at][1], gps[at][2]) if at >= 0 and gps[at][1] is not None and gps[at][2] is not None else None)
    return found


def unix_at(gps: list, ns: np.ndarray) -> list[float | None]:
    """The GPS clock at each time, seconds: its last fix at or before it [t_ns, latitude, longitude, unix_ms] and the time
    since. None before the first."""
    fixes = [row for row in gps if row[3]]
    times = [row[0] for row in fixes]
    found = []
    for t in ns:
        at = bisect.bisect_right(times, int(t)) - 1
        found.append(None if at < 0 or t < 0 else fixes[at][3] / 1000 + (int(t) - times[at]) / NS)
    return found


def drive_inputs(frames: list[dict], ns: np.ndarray, merged: dict, readings: list | None,
                 root: Path | None, boxes: list | None = None, every: tuple | None = None) -> dict[str, np.ndarray]:
    """{group: (frames, size) float32}: see the module's text. Nothing after a frame reaches it. every: (readings, their
    boxes) with the signs of another road among them (all_readings), what sign_boxes and sign_slots are made from for a brain given the
    boxes of every sign read; None: from the signs taken (readings, boxes), as every other group always is."""
    series, gps = merged.get('series') or {}, merged.get('gps') or []
    seconds = np.array([frame.get('seconds', frame['segment'] * SEGMENT_SECONDS + frame['index']) for frame in frames],
                       dtype=np.float64)
    distance, lead_speed = _last_at(series.get('lead_d') or [], ns), _last_at(series.get('lead_v') or [], ns)
    lead = np.array([BRAIN_INPUTS.lead_row(metres, kph) for metres, kph in zip(distance, lead_speed)], dtype=np.float32)
    gas, gas_known = _pressed(series.get('gas') or [], ns)
    brake, brake_known = _pressed(series.get('brake') or [], ns)
    speed = [BRAIN_INPUTS.speed_row(None if kph is None else kph / 3.6) for kph in _last_at(series.get('v_ego') or [], ns)]
    countries = countries_so_far(gps, ns, root)
    country = np.array([BRAIN_INPUTS.country_row(name) for name in countries], dtype=np.float32)
    unix = unix_at(gps, ns)
    hour = np.array([BRAIN_INPUTS.hour_row(BRAIN_INPUTS.local_hour(moment, name))
                     for moment, name in zip(unix, countries)], dtype=np.float32)
    hour_tz = np.array([BRAIN_INPUTS.hour_row(BRAIN_INPUTS.zone_hour(moment, name, position), 'hour_tz')
                        for moment, name, position in zip(unix, countries, positions_so_far(gps, ns))], dtype=np.float32)
    country_iso = np.array([BRAIN_INPUTS.country_iso_row(name) for name in countries], dtype=np.float32)
    signs, plate, plate_hours, plate_wet = sign_inputs(seconds, readings)
    # The map's limit the comma had at each frame (liveMapDataSP, km/h in the drive's series), none where it was not valid.
    map_limit = np.array([BRAIN_INPUTS.map_limit_row(kph if valid is True and isinstance(kph, (int, float)) else None)
                          for kph, valid in zip(_last_at(series.get('map_limit') or [], ns),
                                                _last_at(series.get('map_valid') or [], ns))], dtype=np.float32)
    return {'signs': signs, 'plate': plate, 'plate_hours': plate_hours, 'plate_wet': plate_wet,
            'hour': hour.reshape(len(ns), INPUT_SIZES['hour']),
            'lead': lead.reshape(len(ns), INPUT_SIZES['lead']), 'country': country.reshape(len(ns), INPUT_SIZES['country']),
            'pedals': np.stack([gas, brake, gas_known * brake_known], axis=1),
            'speed': np.array(speed, dtype=np.float32).reshape(len(ns), INPUT_SIZES['speed']),
            'engaged': engaged_inputs(series, ns), 'sign_distance': sign_distance_inputs(ns, merged, readings, boxes),
            'motion': motion_inputs(series, ns), 'road_signs': road_sign_inputs(seconds, readings),
            'sign_boxes': box_inputs(seconds, *(every if every is not None else (readings, boxes))),
            'light_boxes': box_inputs(seconds, readings, boxes, 'light_boxes'),
            'sign_slots': box_inputs(seconds, *(every if every is not None else (readings, boxes)), 'sign_slots'),
            'country_iso': country_iso.reshape(len(ns), INPUT_SIZES['country_iso']),
            'hour_tz': hour_tz.reshape(len(ns), INPUT_SIZES['hour_tz']),
            'map_limit': map_limit.reshape(len(ns), INPUT_SIZES['map_limit']),
            'standstill': standstill_inputs(series, ns)}


def inputs_sha256() -> str:
    """The hash of the car's file of the inputs, for the checkpoint: the car refuses a network made with another."""
    return hashlib.sha256(BRAIN_INPUTS_PATH.read_bytes()).hexdigest()


def memory_cuts(ns: np.ndarray) -> set[int]:
    """The frames the memory starts again at: after MEMORY_GAP_SECONDS without a frame."""
    known = np.flatnonzero(ns >= 0)
    return {int(at) for at in known[1:][np.diff(ns[known]) > BRAIN_INPUTS.MEMORY_GAP_SECONDS * NS]}


def intervention_answers(ns, merged, clips):
    """Only the selected interval answers. Recheck ownership against the current logs."""
    values = np.full(len(ns), -1, dtype=np.int64)
    out = np.full(len(ns), OUTSIDE_REVIEW, dtype=np.int64)
    speeds = np.array([-1 if v is None else v for v in driver_speed(merged, ns)], dtype=np.int64)
    owners = interventions.ownership(merged)
    human = np.array([owners.at(t) == 'driver' for t in ns], dtype=bool)
    for clip in clips:
        inside = (ns >= clip['start_ns']) & (ns < clip['end_ns'])
        if clip['decision'] == 'block':
            values[inside] = clip['kph']
        else:
            out[inside & ~human] = CRUISE
            inside &= human
            values[inside] = speeds[inside]
        out[inside] = np.where(values[inside] < 0, NO_SPEED, np.where(values[inside] == 0, STOPPED, 0))
    return speed_class(values), out


def _clip_frames(frames, partitions, cells, clips, log):
    """Keep context around the intervention; never split an event between train and held-out places."""
    times = np.array([-1 if f['ns'] is None else f['ns'] for f in frames], dtype=np.int64)
    places = np.asarray(partitions)
    keep = np.zeros(len(times), dtype=bool)
    accepted = []
    for clip in clips:
        start, end = interventions.window(clip['at_ns'], clip['start_ns'], clip['end_ns'])
        context = (times >= max(0, start)) & (times < end)
        if len(set(places[context]) - {'buffer'}) > 1:
            log(f"{clip['event']}: intervention crosses frozen partitions, left out")
            continue
        if not ((times >= clip['start_ns']) & (times < clip['end_ns'])).any():
            log(f"{clip['event']}: no frame in the selected interval, left out")
            continue
        accepted.append(clip)
        keep |= context
    indices = np.flatnonzero(keep)
    cuts = set((np.flatnonzero(np.diff(indices) != 1) + 1).tolist())
    # Two valid windows can touch, or share only buffer frames. Do not carry
    # state from one partition into the next through that shared context.
    named = np.flatnonzero(places[indices] != 'buffer')
    for left, right in zip(named, named[1:]):
        if places[indices[left]] != places[indices[right]]:
            cuts.add(int(left + 1))
    return ([frames[i] for i in indices], [partitions[i] for i in indices], [cells[i] for i in indices], accepted, cuts)


def drive_targets(root: Path, route: str, labels: dict, merged: dict, split: dict, *, rate: float = 1.0,
                  need_pictures: bool = True, inputs: bool = True, kinds: tuple[str, ...] = (), types: bool = False,
                  models: Path | None = None, other_road_boxes: bool = False, clips=None, log=print) -> dict:
    """A drive for the training at rate frames a second (1 or RATE_HZ): frames, ns, partitions, cells, cuts (memory_cuts),
    speed (class per frame), speed_out (why a frame is out of the loss, 0 when in), speed_weight, blocks (Speed review's),
    blocked (a block with a speed holds there), works, works_weight, road, road_weight (road_answers, a column for each of
    kinds: road_kinds), road_type, type_weight, typed_by_person (type_answers), types (the frames without a road type
    answer nothing: see the module's text), measured (the frames a measure counts: one a
    second, so that it reads the same at both rates), inputs, own_kph (the car's speed as the dashboard shows it, in the
    labels' units: drive_logs.dashboard_speed; NaN unknown; for the measure, no input), signs_read, boxes_read (the
    record has the boxes of its signs: sign_boxes), applicability, applicability_weight (whose road the speed sign of
    each slot of sign_slots is of, 1 of another road, where a reviewed box says it: applicability_answers),
    applicability_reviewed (the reviewed boxes of the drive
    with a label), other_road_boxes (as asked: sign_boxes holds every sign read, those of another road too, for a brain
    that learns whose road a sign is of; False, the signs taken), other_boxes_read (the record has the boxes of the
    signs of another road), reader (what read
    them), pictures (at RATE_HZ, the brain's pictures are there), no_picture_s (seconds of the drive with an answer of the
    speed and no frame with its picture: prepare keeps only the slow ones at the start and the end of a drive).
    labels: read_labels' of the drive, NO_LABELS without a block or a mark. need_pictures=False (a dry run): a frame
    without its picture keeps its answers. inputs=False (only what the answers are, for summary): inputs is None, since
    the country of every frame is most of the time a drive takes. models: the release its signs were read with
    (road_type_signs.cache_path; None: the car's of the sunnypilot clone)."""
    frames = drive_frames(root, route, merged)
    partitions = frame_partitions(route, frames, split)
    cells = frame_cells(frames)
    record = load_signs(root, route, models)
    if rate == RATE_HZ:
        frames, partitions, cells = brain_frames(root, frames, partitions, cells, merged, record)
    elif rate != 1.0:
        raise ValueError(f'the brain runs at 1 or {RATE_HZ:g} frames a second, not {rate}')
    cuts = set()
    if clips is not None:
        frames, partitions, cells, clips, cuts = _clip_frames(frames, partitions, cells, clips, log)
        if not frames:
            raise FramesChanged(f'{route}: no selected intervention has frames in one frozen partition')
    ns = np.array([-1 if frame['ns'] is None else frame['ns'] for frame in frames], dtype=np.int64)
    usable = np.array([frame['ns'] is not None and (frame['present'] or not need_pictures) for frame in frames], dtype=bool)
    blocks = labels['blocks'] if clips is None else [c for c in clips if c['decision'] == 'block']

    def answers(times):
        if clips is not None:
            return intervention_answers(times, merged, clips)
        return speed_answers(times, driver_speed(merged, times), blocks, machine_held(merged, times))

    speed, speed_out = answers(ns)
    future_clip = {}
    if clips is not None:
        # The same precedence as intervention_answers for adjacent or overlapping reviews.
        clip_id = np.zeros(len(ns), dtype=np.int64)
        for number, clip in enumerate(clips, 1):
            clip_id[(ns >= clip['start_ns']) & (ns < clip['end_ns'])] = number
        future_clip['future_speed_clip'] = clip_id
    pictured = (speed_out == 0) & np.array([frame['ns'] is not None and frame['present'] for frame in frames], dtype=bool)
    speed_out[~usable & (speed_out != OUTSIDE_REVIEW)] = NO_FRAME
    if clips is not None:
        # Context and any missing/changed handover feed memory but no training head.
        usable &= (speed_out == 0) | (speed_out == STOPPED)
    speed[~usable] = -1
    blocked = np.zeros(len(ns), dtype=bool)
    for block in blocks:
        if block['kph'] is not None:
            blocked |= (ns >= block['start_ns']) & (ns < block['end_ns'])
    works, works_weight = works_answers(ns, labels['works'], labels['checked_ns'])
    works_weight[~usable] = 0
    road, road_weight = road_answers(ns, labels.get('road', []), labels.get('road_checked', {}), kinds)
    road_weight[~usable] = 0
    road_type, typed_by_person = type_answers(root, route, frames)
    typed = road_type >= 0
    applicability = applicability_answers(root, route, frames, record)
    applicability['weight'][~usable] = 0
    if types:
        speed_out[(speed_out == 0) & ~typed] = NO_TYPE
        speed[~typed] = -1
        works_weight[~typed] = 0
        road_weight[~typed] = 0
        applicability['weight'][~typed] = 0
    readings = record['readings'] if record else None
    own = _last_at(drive_logs.dashboard_speed(merged), ns)
    span = merged.get('span') or [None, None]
    taught = 0
    if span[0] is not None and span[1] is not None:
        grid = np.arange(int(span[0]), int(span[1]), int(NS / rate), dtype=np.int64)
        taught = int((answers(grid)[1] == 0).sum())
    return {'route': route, 'rate': rate, 'frames': frames, 'ns': ns, 'partitions': partitions,
            'own_kph': np.array([np.nan if kph is None else kph for kph in own], dtype=np.float32),
            'cells': cells, 'cuts': memory_cuts(ns) | cuts, 'speed': speed, 'speed_out': speed_out,
             'speed_weight': (speed_out == 0).astype(np.float32), **future_clip,
            'stand_weight': ((speed_out == STOPPED) & (typed | (not types))).astype(np.float32),
            'blocks': blocks, 'blocked': blocked,
            'works': works, 'works_weight': works_weight, 'road': road, 'road_weight': road_weight, 'road_kinds': list(kinds),
            'road_type': road_type, 'type_weight': (typed & usable).astype(np.float32), 'typed_by_person': typed_by_person,
            'types': types,
            'applicability': applicability['target'], 'applicability_weight': applicability['weight'],
            'applicability_reviewed': applicability['reviewed'],
            'other_road_boxes': other_road_boxes, 'other_boxes_read': record is not None and 'other_boxes' in record,
            'measured': np.array([not frame.get('step') for frame in frames], dtype=bool),
            'marks': [mark for mark in labels['works'] if mark['end_ns'] is not None],
            'inputs': drive_inputs(frames, ns, merged, readings, root, record.get('boxes') if record else None,
                                   all_readings(record) if other_road_boxes else None)
            if inputs else None,
            'signs_read': readings is not None,
            'standstill_read': drive_logs.standstill_read(merged),
            'boxes_read': record is not None and record.get('boxes') is not None,
            'reader': record.get('fingerprint') if record else None,
            'pictures': rate == 1.0 or pictures_ready(root, record),
            'no_picture_s': max(round((taught - int(pictured.sum())) / rate), 0)}


def keep_sites_whole(drives: list[dict]) -> None:
    """Train frames of a held-out works site, and of any site on its areas, become buffer: see the module's text."""
    sites = []
    for drive in drives:
        for mark in drive['marks']:
            near = np.flatnonzero((drive['ns'] >= mark['start_ns'] - SITE_MARGIN_S * NS) &
                                  (drive['ns'] < mark['end_ns'] + SITE_MARGIN_S * NS))
            sites.append((drive, near, {drive['cells'][i] for i in near} - {None}))
    held = set()
    for drive, near, cells in sites:
        if any(drive['partitions'][i] in HELD_OUT for i in near):
            held |= cells
    for drive, near, cells in sites:
        if cells & held:
            for i in near:
                if drive['partitions'][i] == 'train':
                    drive['partitions'][i] = 'buffer'


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def dataset(root: Path, merged_of, routes: list[str] | None = None, log=_say, *, rate: float = 1.0,
            need_pictures: bool = True, inputs: bool = True, types: bool = False, networks: dict | None = None,
            other_road_boxes: bool = False) -> list[dict]:
    """Every drive of training_routes (or only routes), as drive_targets at rate with its labels (inputs and types as
    there), each with reader_current: read by the car's reader of today (networks: by the networks chosen for the
    brain, sign_networks.load's, their release; None: the car's release of the sunnypilot clone). merged_of(route): the drive's joined logs, None
    before a scan. Assisted drives without selected clips, unexpectedly engaged dashcam drives, and frozen drives
    whose frames changed are left out with a line in log. Sites stay whole only across the drives asked for. Every drive
    has the kinds of road of today (road_kinds), in the same columns. other_road_boxes: sign_boxes with every sign read,
    those of another road too (drive_targets): for a brain that learns whose road a sign is of, and for one that learnt
    so (its checkpoint's other_road_boxes)."""
    split = read_split(root)
    kinds = road_kinds(root)
    models = networks['models'] if networks else None
    reader = fingerprint(package_path(), models=models)
    left_out: dict[str, str] = {}
    labels = read_labels(root)
    dashcam, reviews = _training_sources(root, left_out)
    trainable = sorted(dashcam.keys() | reviews.keys())
    for route in sorted(set(labels) | set(routes or ()) | set(left_out)):
        if route not in trainable and (routes is None or route in routes):
            log(f"{route}: {left_out.get(route, 'no finished scan or no frames')}, left out")
    drives = []
    for route in trainable:
        if routes is not None and route not in routes:
            continue
        merged = merged_of(route)
        if merged is None:
            log(f'{route}: no scan, left out')
            continue
        engaged = engaged_series(merged)
        if engaged and route not in reviews:
            log(f"{route}: openpilot drove ({', '.join(engaged)} on), left out")
            continue
        try:
            drive = drive_targets(root, route, labels.get(route, NO_LABELS), merged, split, rate=rate,
                                  need_pictures=need_pictures, inputs=inputs, kinds=kinds, types=types, models=models,
                                  other_road_boxes=other_road_boxes, clips=reviews.get(route), log=log)
        except FramesChanged as error:
            log(f'{error}, left out')
            continue
        drives.append({**drive, 'reader_current': drive['reader'] == reader})
    keep_sites_whole(drives)
    return drives


def check_drives(drives: list[dict]) -> None:
    """Raises on what would train wrong without a word: see the module's text."""
    empty = [drive['route'] for drive in drives if not len(drive['frames'])]
    if empty:
        raise ValueError(f'drives with no frame: {", ".join(empty)}')
    unread = [drive['route'] for drive in drives if not drive['signs_read']]
    if unread:
        raise ValueError(f'drives with no reading of the signs: {", ".join(unread)}. Run {READ_COMMAND}')
    other = [drive['route'] for drive in drives if not drive['reader_current']]
    if other:
        raise ValueError(f"drives read by another reader than the car's of today: {', '.join(other)}. Run {READ_COMMAND}")
    boxless = [drive['route'] for drive in drives if not drive.get('boxes_read', True)]
    if boxless:
        raise ValueError('drives read before the boxes of the signs were kept, which the brain now gets (sign_boxes): '
                         f'{", ".join(boxless)}. Run {READ_COMMAND}')
    blind = [drive['route'] for drive in drives if drive.get('other_road_boxes') and not drive.get('other_boxes_read', True)]
    if blind:
        raise ValueError('drives read before the boxes of the signs of another road were kept, which this brain gets '
                         f'(sign_boxes): {", ".join(blind)}. Run {READ_COMMAND}')
    bare = [drive['route'] for drive in drives if not drive.get('pictures', True)]
    if bare:
        raise ValueError(f"drives without the brain's pictures: {', '.join(bare)}. Run {READ_COMMAND}")
    still = [drive['route'] for drive in drives if not drive.get('standstill_read', True)]
    if still:
        raise ValueError("drives whose logs were read before carState.standstill was kept, which the brain now gets "
                         f"(standstill): {', '.join(still)}. Read the logs on Data › Speed review")


def loss_weights(drive: dict, partition: str) -> tuple[np.ndarray, np.ndarray]:
    """(speed weight, works weight) of a drive in one partition: the rest of the drive still runs through the memory."""
    inside = np.array([name == partition for name in drive['partitions']], dtype=np.float32)
    return drive['speed_weight'] * inside, drive['works_weight'] * inside


FUTURE_SPEED_HORIZONS = (2, 4)


def future_speed_targets(drive: dict, partition: str, stand: bool) -> tuple[np.ndarray, np.ndarray]:
    """Four-Hz signed speed changes in km/h and an independent mask per horizon.

    The whole window must have labelled, contiguous ticks. A cut at its first tick
    is safe; one between the endpoints is not. Chunk boundaries are irrelevant.
    """
    ns = np.asarray(drive['ns'], dtype=np.int64)
    classes = np.asarray(drive['speed'])
    speed = class_kph(classes)
    valid = (np.asarray(drive['speed_weight']) > 0) & (classes >= 0)
    if stand:
        stopped = np.asarray(drive['stand_weight']) > 0
        valid |= stopped
        speed = np.where(stopped, 0, speed)
    valid &= (ns >= 0) & (np.asarray(drive['partitions']) == partition)
    valid &= ~np.asarray(drive.get('future_speed_excluded', False), dtype=bool)
    tick = int(NS / RATE_HZ)
    tolerance = tick // 2
    broken = np.zeros(len(ns), dtype=bool)
    broken[1:] = np.abs(np.diff(ns) - tick) > tolerance
    if 'future_speed_clip' in drive:
        broken[1:] |= np.diff(drive['future_speed_clip']) != 0
    broken[list(drive['cuts'])] = True
    invalid_count = np.r_[0, np.cumsum(~valid)]
    cut_count = np.r_[0, np.cumsum(broken)]
    target = np.zeros((len(ns), len(FUTURE_SPEED_HORIZONS)), dtype=np.float32)
    mask = np.zeros_like(target, dtype=bool)
    for column, seconds in enumerate(FUTURE_SPEED_HORIZONS):
        steps = int(seconds * RATE_HZ)
        if len(ns) <= steps:
            continue
        first = np.arange(len(ns) - steps)
        last = first + steps
        eligible = ((invalid_count[last + 1] == invalid_count[first])
                    & (cut_count[last + 1] == cut_count[first + 1])
                    & (np.abs(ns[last] - ns[first] - seconds * NS) <= tolerance))
        rows = first[eligible]
        mask[rows, column] = True
        target[rows, column] = speed[rows + steps] - speed[rows]
    return target, mask


def stand_answers(drive: dict, partition: str) -> tuple[np.ndarray, np.ndarray]:
    """For a brain trained to stand (#117 step B), whose class 0 is 0 km/h (brain_net.stand_table): (the class of each
    frame in that table, the stopped frames of one partition with their weight, stand_weight). A stopped frame answers
    class 0, every other answer moves one class up, and -1 stays without one. drive['speed'] stays in today's table, as
    every measure, copy and swap reads it."""
    inside = np.array([name == partition for name in drive['partitions']], dtype=np.float32)
    stopped = drive['stand_weight'] * inside if 'stand_weight' in drive else np.zeros(len(inside), dtype=np.float32)
    speed = np.where(stopped > 0, 0, np.where(drive['speed'] >= 0, drive['speed'] + 1, -1)).astype(np.int64)
    return speed, stopped


def road_weights(drive: dict, partition: str) -> np.ndarray | None:
    """The road weight (frames, kinds) of a drive in one partition; None for a drive without the kinds of road."""
    if 'road_weight' not in drive:
        return None
    inside = np.array([name == partition for name in drive['partitions']], dtype=np.float32)
    return drive['road_weight'] * inside[:, None]


def type_weights(drive: dict, partition: str) -> np.ndarray | None:
    """The road type's weight of a drive in one partition; None for a drive without it."""
    if 'type_weight' not in drive:
        return None
    inside = np.array([name == partition for name in drive['partitions']], dtype=np.float32)
    return drive['type_weight'] * inside


def applicability_weights(drive: dict, partition: str) -> np.ndarray | None:
    """The weight of whose road a sign is of (frames, columns) of a drive in one partition; None for a drive without it."""
    if 'applicability_weight' not in drive:
        return None
    inside = np.array([name == partition for name in drive['partitions']], dtype=np.float32)
    return drive['applicability_weight'] * inside[:, None]


def applicability_counts(drives: list[dict]) -> dict:
    """What the reviews give whose road a sign is of, on these drives: {'reviewed': the reviewed boxes with a label,
    'partitions': {name: {'ours', 'another'}}: the columns answered, by what they say, on every frame (a reviewed frame
    is not one a second); 'unread': the drives not read yet with the boxes of the signs of another road, which answer
    nothing until they are (the training reads them first)}."""
    parts = {name: {'ours': 0, 'another': 0} for name in ('train', 'validation', 'test', 'buffer')}
    for drive in drives:
        for name, part in parts.items():
            weight = applicability_weights(drive, name)
            if weight is not None:
                part['another'] += int((weight * drive['applicability']).sum())
                part['ours'] += int((weight * (1 - drive['applicability'])).sum())
    return {'reviewed': sum(int(drive.get('applicability_reviewed') or 0) for drive in drives), 'partitions': parts,
            'unread': sum(1 for drive in drives if not drive.get('other_boxes_read', True))}


def applicability_counts_text(counts: dict) -> str:
    """applicability_counts for a log."""
    parts = ', '.join(f"{name} {part['ours']} of our road and {part['another']} of another"
                      for name, part in counts['partitions'].items() if name != 'buffer')
    unread = counts.get('unread')
    return (f"Whose road a sign is of: {counts['reviewed']} reviewed speed signs on these drives; the slots of "
            f"sign_slots they answer: {parts}"
            + (f" ({unread} drive{'' if unread == 1 else 's'} not read yet with the boxes of the signs of another road: "
               f"{'it answers' if unread == 1 else 'they answer'} nothing until read)" if unread else ''))


def other_hour(hour: np.ndarray, hours: float) -> np.ndarray:
    """The hour group with the clock moved by hours on every frame. An unknown hour stays unknown."""
    sin, cos, angle = hour[:, 0], hour[:, 1], 2 * np.pi * hours / 24
    return np.stack([sin * np.cos(angle) + cos * np.sin(angle), cos * np.cos(angle) - sin * np.sin(angle), hour[:, 2]],
                    axis=1).astype(np.float32)


def _clock(hour: np.ndarray) -> np.ndarray:
    return np.arctan2(hour[:, 0], hour[:, 1]) / (2 * np.pi) * 24 % 24


def _plate_window(drive: dict) -> tuple[np.ndarray, np.ndarray]:
    """(from, how many hours) of the plate on each frame: the hours read, the night when none were."""
    hours = drive['inputs']['plate_hours']
    start = np.where(hours[:, 4] > 0, np.rint(_clock(hours[:, :2])), NIGHT_FROM)
    end = np.where(hours[:, 4] > 0, np.rint(_clock(hours[:, 2:4])), NIGHT_TO)
    return start % 24, (end - start) % 24


def _inside(clock: np.ndarray, window: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return (clock - window[0]) % 24 < window[1]


def _hours_plate(drive: dict) -> np.ndarray:
    return drive['inputs']['plate'][:, BRAIN_INPUTS.PLATES.index('time')] > 0


def _wet_plate(drive: dict) -> np.ndarray:
    return drive['inputs']['plate_wet'][:, 0] > 0


def plates_in_train(drives: list[dict]) -> bool:
    """Whether a brain trained on these drives learnt the plate: a plate of hours on a frame of train with a speed to answer.
    The car gives a brain its plates only then (contract step.plates), since weights never trained are no reading."""
    return any(bool((_hours_plate(drive) & (loss_weights(drive, 'train')[0] > 0)).any()) for drive in drives)


def hours_in_train(drives: list[dict]) -> bool:
    """Whether a brain trained on these drives learnt the hours of a plate: as plates_in_train, with hours read."""
    return any(bool(((drive['inputs']['plate_hours'][:, 4] > 0) & (loss_weights(drive, 'train')[0] > 0)).any())
               for drive in drives)


def wet_in_train(drives: list[dict]) -> bool:
    """Whether a brain trained on these drives learnt the plate for wet roads: as plates_in_train."""
    return any(bool((_wet_plate(drive) & (loss_weights(drive, 'train')[0] > 0)).any()) for drive in drives)


HOUR_GROUPS = ('hour', 'hour_tz')  # both a clock as (sin, cos, known): a brain learns one of the two


def _with_hour(drive: dict, groups: tuple[str, ...], hours: float) -> dict:
    inputs = {**drive['inputs'], **{name: other_hour(drive['inputs'][name], hours) for name in HOUR_GROUPS}}
    return {**drive, 'inputs': inputs, 'extra': pack_inputs(inputs, groups)}


def sign_kph(signs: np.ndarray) -> np.ndarray:
    """The km/h of the number confirmed in the rows of the signs input."""
    return np.rint(signs[:, 0] * BRAIN_INPUTS.SIGN_KPH_SCALE).astype(np.int64)


def night_frames(drive: dict) -> tuple[np.ndarray, np.ndarray]:
    """(the frames a night copy can answer, the class of the number on each): see the module's text."""
    signs, hour = drive['inputs']['signs'], drive['inputs']['hour']
    kph = sign_kph(signs)
    a_class = (kph >= SIGN_STEP_KPH) & (kph <= BRAIN_MAX_KPH) & (kph % SIGN_STEP_KPH == 0) & (signs[:, 6] == 0)
    plated, label = _hours_plate(drive) & a_class, class_kph(drive['speed'])
    answers = (hour[:, 2] > 0) & ~_inside(_clock(hour), _plate_window(drive)) & (loss_weights(drive, 'train')[0] > 0)
    frames = plated & answers & (label > kph)
    for passage in np.split(np.arange(len(kph)), np.flatnonzero((np.diff(kph) != 0) | (np.diff(plated) != 0)) + 1):
        if (answers[passage] & (np.abs(label[passage] - kph[passage]) <= SWAP_TOLERANCE_KPH)).any():
            frames[passage] = False
    return frames, speed_class(kph)


def night_copy(drive: dict, groups: tuple[str, ...], rng) -> dict | None:
    """The drive with its first frame to answer at a random hour of its plate's, the number the answer of the frames that
    fall in their plate's hours: see the module's text. None with nothing to answer."""
    frames, number = night_frames(drive)
    if not frames.any():
        return None
    clock = _clock(drive['inputs']['hour'])
    window, first = _plate_window(drive), np.flatnonzero(frames)[0]
    hours = window[0][first] + rng.uniform(0, window[1][first]) - clock[first]
    answered = frames & _inside((clock + hours) % 24, window)
    copy = {**_with_hour(drive, groups, hours), 'speed': np.where(answered, number, drive['speed']),
            'future_speed_excluded': True,
            'speed_weight': answered.astype(np.float32), 'works_weight': np.zeros_like(drive['works_weight'])}
    if 'stand_weight' in drive:
        copy['stand_weight'] = np.zeros_like(drive['stand_weight'])
    if 'road_weight' in drive:
        copy['road_weight'] = np.zeros_like(drive['road_weight'])
    if 'type_weight' in drive:
        copy['type_weight'] = np.zeros_like(drive['type_weight'])
    if 'applicability_weight' in drive:
        copy['applicability_weight'] = np.zeros_like(drive['applicability_weight'])
    return copy


def swap_passages(drive: dict, partition: str = 'train') -> list[np.ndarray]:
    """The passages of a number of SWAPS with an answer of this partition, in force, all such answers within
    SWAP_TOLERANCE_KPH of the number and no block of Speed review in them: see the module's text."""
    signs = drive['inputs']['signs']
    kph, label = sign_kph(signs), class_kph(drive['speed'])
    answers = (loss_weights(drive, partition)[0] > 0) & (signs[:, 6] == 0)
    blocked = drive.get('blocked')
    blocked = np.zeros(len(kph), dtype=bool) if blocked is None else blocked
    found = []
    for passage in np.split(np.arange(len(kph)), np.flatnonzero(np.diff(kph) != 0) + 1):
        number, asked = int(kph[passage[0]]), passage[answers[passage]]
        near = np.abs(label[asked] - number) <= SWAP_TOLERANCE_KPH
        said = asked[near]
        # Before the sign the speed may still be the one before it: the number is read some way ahead of it.
        if number in SWAPS and len(said) and near[asked >= said[0]].all() and not blocked[passage].any():
            found.append(passage)
    return found


def _slot_rows(rows: np.ndarray) -> np.ndarray:
    """View the sign slots without the two columns that describe the whole row."""
    return rows[:, :-2].reshape(len(rows), BRAIN_INPUTS.SIGN_SLOTS, BRAIN_INPUTS.SLOT_NUMBERS)


def _matching_slots(slots: np.ndarray, number: int) -> np.ndarray:
    """Slots of speed signs with this known number, not another sign or the end of a limit."""
    return ((slots[..., 0] > 0) & (slots[..., 5] == 0) & (slots[..., 7] > 0) & (slots[..., 8] == 0)
            & (np.rint(slots[..., 6] * BRAIN_INPUTS.SIGN_KPH_SCALE) == number))


def _swap_slot_numbers(rows: np.ndarray, ticks, number: int) -> None:
    """Change only the number of matching slots on the given ticks in a copied sign_slots array."""
    slots = _slot_rows(rows[ticks])
    slots[..., 6][_matching_slots(slots, number)] = SWAPS[number] / BRAIN_INPUTS.SIGN_KPH_SCALE
    rows[ticks, :-2] = slots.reshape(len(slots), BRAIN_INPUTS.SIGN_SLOTS * BRAIN_INPUTS.SLOT_NUMBERS)


def swapped(drive: dict, passages: list[np.ndarray], groups: tuple[str, ...]) -> dict:
    """The drive with the number of these passages, and what says it, as the other of its family: see the module's text."""
    signs, speed, label = drive['inputs']['signs'].copy(), drive['speed'].copy(), class_kph(drive['speed'])
    limit = drive['inputs']['map_limit'].copy()
    slots = drive['inputs'].get('sign_slots')
    if slots is not None:
        slots = slots.copy()
    scale = BRAIN_INPUTS.SIGN_KPH_SCALE
    for passage in passages:
        number = int(sign_kph(signs[passage[:1]])[0])
        said = passage[(np.abs(label[passage] - number) <= SWAP_TOLERANCE_KPH) & (signs[passage, 6] == 0) &
                       (drive['speed'][passage] >= 0)]
        single = passage[np.rint(signs[passage, 8] * scale) == number]
        # The map that says the passage's number says the other one too: a copy with the sign at 60 and the map still
        # at 50 would teach a disagreement nobody saw, always settled for the sign.
        agreed = passage[(limit[passage, 1] > 0) & (np.rint(limit[passage, 0] * scale) == number)]
        signs[passage, 0] = signs[single, 8] = limit[agreed, 0] = SWAPS[number] / scale
        if slots is not None:
            _swap_slot_numbers(slots, passage, number)
        # His speed off the number by as much as before: 52 past a 50 is 62 past a 60.
        speed[said] = speed_class(np.clip(label[said] + SWAPS[number] - number, 1, BRAIN_MAX_KPH))
    inputs = {**drive['inputs'], 'signs': signs, 'map_limit': limit}
    if slots is not None:
        inputs['sign_slots'] = slots
    return {**drive, 'inputs': inputs, 'speed': speed,
            'future_speed_excluded': drive.get('future_speed_excluded', False) | (speed != drive['speed']),
            'extra': pack_inputs(inputs, groups)}


def _half_swapped(drive: dict, groups: tuple[str, ...], rng) -> dict:
    passages = [passage for passage in swap_passages(drive) if rng.random() < .5]
    return swapped(drive, passages, groups) if passages else drive


MAP_GROUP = 'map_limit'


def without_map(drive: dict, groups: tuple[str, ...], frames=None) -> dict:
    """The drive with no map on these frames (a slice or indexes; None: on all of it): the row the car gives a brain
    when liveMapDataSP is not valid or does not come, map_limit_row(None)."""
    limit = drive['inputs'][MAP_GROUP].copy()
    limit[slice(None) if frames is None else frames] = BRAIN_INPUTS.map_limit_row(None)
    inputs = {**drive['inputs'], MAP_GROUP: limit}
    return {**drive, 'inputs': inputs, 'extra': pack_inputs(inputs, groups)}


def _map_off_stretch(drive: dict, groups: tuple[str, ...], rng) -> dict:
    """The drive with no map on one stretch of it, between two frames taken at random: see the module's text. As it is
    for a brain that does not learn the map."""
    frames = len(drive['partitions'])
    if MAP_GROUP not in groups or frames < 2:
        return drive
    first, last = sorted(rng.randrange(frames + 1) for _ in range(2))
    return without_map(drive, groups, slice(first, last)) if last > first else drive


def epoch_drives(drives: list[dict], groups: tuple[str, ...], rng) -> list[dict]:
    """What an epoch of training goes through, new every epoch: the drives with a moved clock, half of their numbers
    swapped and, for a brain that learns the map's limit, no map on a stretch taken at random; and the night copies. See
    the module's text. Never for a measure: drives stays as it is."""
    found = []
    for drive in drives:
        if (_hours_plate(drive) & (np.array(drive['partitions']) == 'train')).any():
            copy = night_copy(drive, groups, rng)
            seen = _map_off_stretch(_half_swapped(drive, groups, rng), groups, rng)
            found += [seen] if copy is None else [seen, copy]
        else:
            seen = _half_swapped(_with_hour(drive, groups, rng.uniform(0, 24)), groups, rng)
            found.append(_map_off_stretch(seen, groups, rng))
    return found


def drive_chunks(length: int, chunk: int, offset: int = 0) -> list[tuple[int, int]]:
    """(from, to) of the pieces of a drive in order, covering every frame once: the first one offset frames long (a
    different offset every epoch moves the cuts), then chunk frames each. The state goes from one to the next."""
    edges = [0, *range(offset or chunk, length, chunk), length]
    return [(first, last) for first, last in zip(edges, edges[1:]) if first < last]


def learning_pieces(partitions: list[str], chunk: int, offset: int = 0, cuts: set[int] = frozenset()) -> list[tuple[int, int, bool, bool]]:
    """(from, to, learn, fresh) of a drive in order, fresh: the memory starts again here. The pieces never mix train with the
    rest, and frames of test and validation are in none: their pictures run through nothing that moves a weight, not even
    through the memory, which starts again after them. cuts: frames it starts again at anyway."""
    def kind(name: str) -> str:
        return 'held' if name in HELD_OUT else name == 'train'

    pieces, first, fresh = [], 0, True
    for last in range(1, len(partitions) + 1):
        if last == len(partitions) or kind(partitions[last]) != kind(partitions[first]) or last in cuts:
            learn = partitions[first] == 'train'
            if kind(partitions[first]) == 'held':
                fresh = True
            else:
                for a, b in drive_chunks(last - first, chunk, offset if learn else 0):
                    pieces.append((first + a, first + b, learn, fresh))
                    fresh = False
            first = last
            fresh = fresh or last in cuts
    return pieces


def _per_second(drive: dict) -> dict:
    """The answers of a drive on its measured frames only, one a second."""
    if 'measured' not in drive:
        return {}
    kept = drive['measured']
    found = {'frames': [frame for frame, measured in zip(drive['frames'], kept) if measured],
             'speed_weight': drive['speed_weight'] * kept, 'works_weight': drive['works_weight'] * kept,
             'speed_out': np.where(kept, drive['speed_out'], -1)}
    if 'stand_weight' in drive:
        found['stand_weight'] = drive['stand_weight'] * kept
    if 'road_weight' in drive:
        found['road_weight'] = drive['road_weight'] * kept[:, None]
    if 'type_weight' in drive:
        found['type_weight'] = drive['type_weight'] * kept
    return found


def summary(drives: list[dict]) -> dict:
    """What the labels give the training today: per partition the frames with a speed, the works frames, the frames of
    each kind of road (road: {kind: {in, out}}), per drive the same with why the rest is out and its blocks. Frames one a
    second (the measured ones) at either rate: seconds of the drive."""
    kinds = next((drive['road_kinds'] for drive in drives if 'road_kinds' in drive), [])

    def road_of(drive: dict, here) -> dict:
        if 'road_weight' not in drive:
            return {}
        weight, road = drive['road_weight'][here], drive['road'][here]
        return {kind: {'in': int((weight[:, column] * road[:, column]).sum()),
                       'out': int((weight[:, column] * (1 - road[:, column])).sum())} for column, kind in enumerate(kinds)}

    parts = {name: {'speed': 0, 'stand': 0, 'works_in': 0, 'works_out': 0, 'sites': 0,
                    'road': {kind: {'in': 0, 'out': 0} for kind in kinds}, 'types': {kind: 0 for kind in ROAD_TYPES}}
             for name in ('train', 'validation', 'test', 'buffer')}
    rows = []
    for drive in drives:
        names = np.array(drive['partitions'])
        drive = {**drive, **_per_second(drive)}
        for name, part in parts.items():
            here = names == name
            part['speed'] += int(drive['speed_weight'][here].sum())
            part['stand'] += int(drive['stand_weight'][here].sum()) if 'stand_weight' in drive else 0
            part['works_in'] += int((drive['works_weight'][here] * drive['works'][here]).sum())
            part['works_out'] += int((drive['works_weight'][here] * (1 - drive['works'][here])).sum())
            for kind, count in road_of(drive, here).items():
                part['road'][kind]['in'] += count['in']
                part['road'][kind]['out'] += count['out']
            if 'type_weight' in drive:
                for column, kind in enumerate(ROAD_TYPES):
                    part['types'][kind] += int((drive['type_weight'][here] * (drive['road_type'][here] == column)).sum())
        for mark in drive['marks']:
            inside = np.flatnonzero((drive['ns'] >= mark['start_ns']) & (drive['ns'] < mark['end_ns']))
            if len(inside):
                parts[names[inside[len(inside) // 2]]]['sites'] += 1
        rows.append({'route': drive['route'], 'frames': len(drive['frames']), 'speed': int(drive['speed_weight'].sum()),
                     'stand': int(drive['stand_weight'].sum()) if 'stand_weight' in drive else 0,
                     'out': {name: int((drive['speed_out'] == reason).sum()) for reason, name in OUT_REASONS.items()},
                     'works_in': int((drive['works_weight'] * drive['works']).sum()),
                     'works_out': int((drive['works_weight'] * (1 - drive['works'])).sum()), 'marks': len(drive['marks']),
                     'road': {kind: count for kind, count in road_of(drive, slice(None)).items() if count['in'] or count['out']},
                     'blocks': len(drive.get('blocks') or ()),
                     'typed_s': int(drive['type_weight'].sum()) if 'type_weight' in drive else 0,
                     'typed_by_person_s': int((drive['type_weight'] * drive['typed_by_person']).sum())
                     if 'type_weight' in drive else 0,
                     'signs_read': drive['signs_read'], 'reader_current': drive.get('reader_current', False),
                     'pictures': drive.get('pictures', True), 'no_picture_s': drive['no_picture_s']})
    return {'partitions': parts, 'drives': rows, 'road_kinds': list(kinds), 'road_types': list(ROAD_TYPES),
            'types': any(drive.get('types') for drive in drives), 'applicability': applicability_counts(drives)}


def summary_text(found: dict) -> str:
    lines = ['Per partition (frames, one a second):',
             f"  {'':<11}{'speed':>7}{'stopped':>9}{'works in':>10}{'works out':>11}{'sites':>7}"]
    for name, part in found['partitions'].items():
        lines.append(f"  {name:<11}{part['speed']:>7}{part.get('stand', 0):>9}{part['works_in']:>10}{part['works_out']:>11}"
                     f"{part['sites']:>7}")
    for kind in found.get('road_kinds', []):
        lines.append(f"  {kind}: " + ', '.join(f"{name} {part['road'][kind]['in']} in, {part['road'][kind]['out']} out"
                                               for name, part in found['partitions'].items()))
    for name, part in found['partitions'].items():
        typed = ', '.join(f'{kind} {count}' for kind, count in part.get('types', {}).items() if count)
        lines.append(f"  road types in {name}: {typed or 'none'}")
    if 'applicability' in found:
        lines.append(applicability_counts_text(found['applicability']))
    lines.append('Per drive:')
    for row in found['drives']:
        out = ', '.join(f'{name} {count}' for name, count in row['out'].items() if count)
        signs = 'NOT read' if not row['signs_read'] else 'read' if row['reader_current'] else 'read by ANOTHER reader'
        signs += '' if row.get('pictures', True) else ", the brain's pictures NOT made"
        lines.append(f"  {row['route']}: {row['speed']} of {row['frames']} with a speed ({out}), {row.get('blocks', 0)} "
                     f"blocks; works {row['works_in']} in, {row['works_out']} out, {row['marks']} marks; "
                     + ''.join(f"{kind} {count['in']} in, {count['out']} out; " for kind, count in row.get('road', {}).items()) +
                     f"a road type on {row.get('typed_s', 0)} s ({row.get('typed_by_person_s', 0)} "
                     f"set by a person); signs {signs}; {row['no_picture_s']} seconds with a speed and no picture")
    return '\n'.join(lines)
