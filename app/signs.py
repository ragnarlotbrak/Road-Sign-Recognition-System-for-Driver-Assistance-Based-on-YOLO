"""The 20 sign classes of the detector and the names used in warnings."""

SPEED_LIMIT = "Speed Limit"  # the detector finds the sign, app/speed_reader.py reads the number
NAMES = {  # class name in the model -> name in a warning. The list is in rtsd_yolo11s/results/data.yaml
    "speed_limit": SPEED_LIMIT,
    "stop": "Stop",
    "give_way": "Give Way",
    "main_road": "Main Road",
    "pedestrian_crossing": "Pedestrian Crossing",
    "no_entry": "No Entry",
    "children": "Children",
    "no_overtaking": "No Overtaking",
    "crosswalk_ahead": "Crossing Ahead",
    "speed_bump_ahead": "Speed Bump Ahead",
    "roadworks": "Road Works",
    "side_road": "Side Road Junction",
    "dangerous_curve": "Dangerous Curve",
    "no_stopping": "No Stopping",
    "no_parking": "No Parking",
    "end_of_limit": "End of Limit",
    "obstacle_bypass": "Pass Obstacle",
    "go_straight": "Go Straight",
    "bus_stop": "Bus Stop",
    "parking": "Parking",
}
# The standard COCO weights know only one of our signs. They are used by the PoC and can be set with RSR_MODEL.
COCO_ALIASES = {"stop sign": "Stop"}


def to_sign(class_name):
    """Return the sign name for a model class name, or None if the class is not a sign we warn about."""
    return NAMES.get(class_name) or COCO_ALIASES.get(class_name)
