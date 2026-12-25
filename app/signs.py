"""The 20 sign classes of the project and the mapping from model class names to them."""

SIGNS = (
    "Danger Ahead", "Give Way", "Left Sharp Curve", "No Entry", "No Over Taking", "No Over Taking Trucks",
    "Right Sharp Curve", "Speed Limit 100", "Speed Limit 110", "Speed Limit 120", "Speed Limit 20", "Speed Limit 30",
    "Speed Limit 40", "Speed Limit 50", "Speed Limit 60", "Speed Limit 70", "Speed Limit 80", "Speed Limit 90",
    "Stop", "Turn Right",
)
# The standard COCO weights know only one of our signs. They are a placeholder until models/best.pt is available.
COCO_ALIASES = {"stop sign": "Stop"}


def to_sign(class_name):
    """Return the project sign for a model class name, or None if the class is not a sign we warn about."""
    if class_name in SIGNS:
        return class_name
    return COCO_ALIASES.get(class_name)
