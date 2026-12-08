"""v0.2 label taxonomy for UI privacy region detection."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PrivacyClass:
    id: int
    name: str
    description: str
    color_rgb: tuple[int, int, int]


CLASSES: tuple[PrivacyClass, ...] = (
    PrivacyClass(
        id=0,
        name="chat_sidebar",
        description="AI or app conversation history list (titles, relative timestamps, recent chats)",
        color_rgb=(255, 86, 86),
    ),
    PrivacyClass(
        id=1,
        name="contact_list",
        description="IM contact/group list or group member list (avatars, names, message previews, badges)",
        color_rgb=(64, 186, 255),
    ),
    PrivacyClass(
        id=2,
        name="project_tree",
        description="Workspace project list or IDE file explorer tree",
        color_rgb=(82, 214, 138),
    ),
    PrivacyClass(
        id=3,
        name="browser_tabs",
        description="Browser vertical tab sidebar or bookmark/tab strip exposing browsing history",
        color_rgb=(255, 196, 61),
    ),
)

NAME_TO_ID: dict[str, int] = {c.name: c.id for c in CLASSES}
ID_TO_CLASS: dict[int, PrivacyClass] = {c.id: c for c in CLASSES}
