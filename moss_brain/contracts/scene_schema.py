"""Wire contracts for the visual planner. Scene coordinates use normalized xyxy.

The sealed Oracle format stores each layout box on its owning entity. SceneSpec
also accepts an explicit layout_boxes map (entity id -> box) at its wire boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

BBox = tuple[float, float, float, float]
Level = Literal["required", "preferred", "director_choice"]


@dataclass(frozen=True)
class Entity:
    id: str
    role: str
    subject: str
    bbox_xyxy: BBox
    depth_order: int
    attributes: dict[str, str]


@dataclass(frozen=True)
class Relation:
    subject: str
    predicate: str
    object: str


@dataclass(frozen=True)
class Constraint:
    level: Level
    source: str
    text: str
    entity_id: str | None = None
    attribute: str | None = None
    value: str | None = None


@dataclass(frozen=True)
class SceneSpec:
    schema_version: str
    prompt_id: str
    user_intent: str
    aspect_ratio: str
    camera: dict[str, str]
    lighting: dict[str, str]
    style: dict[str, str]
    entities: tuple[Entity, ...]
    relations: tuple[Relation, ...]
    constraints: tuple[Constraint, ...]

    @property
    def layout_boxes(self) -> dict[str, BBox]:
        return {entity.id: entity.bbox_xyxy for entity in self.entities}


@dataclass(frozen=True)
class RegionRef:
    entity_id: str
    bbox_xyxy: BBox
    mask: str | None = None


@dataclass(frozen=True)
class AssetRef:
    asset_hash: str
    purpose: Literal["identity", "outfit", "pose", "style"]
    entity_id: str
    region: RegionRef | None = None


@dataclass(frozen=True)
class SceneState:
    version: str
    shot_id: str
    identity_attributes: dict[str, dict[str, str]]
    shot_attributes: dict[str, dict[str, str]]
    relations: tuple[Relation, ...]
    occlusion_order: tuple[str, ...]
    assets: tuple[AssetRef, ...] = ()


@dataclass(frozen=True)
class EditOp:
    base_image_id: str
    target_entity: str
    region: RegionRef
    change: str
    preserve: tuple[str, ...]
    strength: float
    parent_version: str


@dataclass(frozen=True)
class Capabilities:
    source_image: bool = False
    reference_images: bool = False
    local_edit: bool = False


@dataclass(frozen=True)
class RenderRequest:
    target: str
    text: str
    source: str | None = None
    reference: tuple[AssetRef, ...] = field(default_factory=tuple)
    mask: RegionRef | None = None
    edit: EditOp | None = None

    def require_supported(self, capabilities: Capabilities) -> None:
        if (self.mask is not None or self.edit is not None) and not capabilities.local_edit:
            raise NotImplementedError("This renderer does not support local editing")
        if self.source is not None and not capabilities.source_image:
            raise NotImplementedError("This renderer does not support source images")
        if self.reference and not capabilities.reference_images:
            raise NotImplementedError("This renderer does not support reference images")

