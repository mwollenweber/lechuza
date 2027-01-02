"""SQLAlchemy models: the design's tables, minus face tables until phase 4."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, validates

Priority = Literal["very_high", "high", "medium", "low", "very_low"]
"""A camera's priority, as ``edge.turns`` ranks it; kept in ``Camera.settings``."""


class Base(DeclarativeBase):
    """Declarative base for every table."""


class Agent(Base):
    """An edge agent; authenticates with a per-agent API key stored hashed."""

    __tablename__ = "agent"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), default="")
    api_key_hash: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(64), default="")
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    health: Mapped[dict[str, object] | None] = mapped_column(JSON)
    """The health report of the agent's last heartbeat that carried one (``AgentHealthIn``)."""
    health_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    offer: Mapped[dict[str, object] | None] = mapped_column(JSON)
    """What a worker that still runs from an edge config file says the file holds: its
    ``settings``, its ``cameras`` and the ``names`` of the secret values they refer to,
    never a value. An admin takes it over on the edge workers page."""
    offer_taken_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    """When an admin took the offer over. The worker then runs without its file."""
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EdgeSettings(Base):
    """The settings every edge worker runs on: one row, one document (``api.edgeconf``)."""

    __tablename__ = "edge_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    """Always 1."""
    settings: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    """The ``agent``, ``hotlist``, ``alerts`` and ``api`` parts of the edge config. No secrets:
    an alert channel names the value that holds its address."""
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Camera(Base):
    """A camera as onboarded in the UI, or as registered by an agent's heartbeat."""

    __tablename__ = "camera"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), default="")
    location: Mapped[str] = mapped_column(String(256), default="")
    address: Mapped[str] = mapped_column(String(200), default="")
    """The street address the camera is at, asked for on the camera forms. Shown to
    admins only, and never sent to the edge. Empty for a camera no form has been saved for."""
    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)
    place_is_default: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    """``lat`` and ``lon`` are the default map centre that migration 0029 gave a camera
    with no place, not where the camera is. A visitor's map does not draw such a camera
    at that point (``api.mapview.sightings``); a new latitude or longitude clears it."""
    owner_id: Mapped[int | None] = mapped_column(
        ForeignKey("app_user.id", ondelete="SET NULL"), index=True
    )
    """The account the camera belongs to: whoever onboarded it, or whom an admin named.
    None for a camera from an edge config file until an admin names one."""
    owner: Mapped[User | None] = relationship(lazy="selectin")

    @validates("lat", "lon")
    def _placed(self, key: str, value: float | None) -> float | None:
        """A latitude or longitude that changes is a real place: it is no longer the default."""
        if value != getattr(self, key):
            self.place_is_default = False
        return value

    adapter: Mapped[str] = mapped_column(String(16), default="")
    agent_id: Mapped[str | None] = mapped_column(ForeignKey("agent.id", ondelete="SET NULL"))
    """The one worker that may run the camera, for a camera only that worker can reach
    (one on its network). None lets any worker run it."""
    runner_id: Mapped[str | None] = mapped_column(ForeignKey("agent.id", ondelete="SET NULL"))
    """The worker a camera any worker may run is given to for now (``queries.cameras_for``)."""
    analytics_alpr: Mapped[bool] = mapped_column(Boolean, default=False)
    analytics_face: Mapped[bool] = mapped_column(Boolean, default=True)
    analytics_police: Mapped[bool] = mapped_column(Boolean, default=False)
    """The edge reads lettering and lights on vehicles. Set in the edge config file for
    an edge camera, and in the UI for one onboarded there."""
    retention_days: Mapped[int] = mapped_column(Integer, default=30)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    """A disabled camera's streams are closed on the edge at the next heartbeat."""
    source: Mapped[str] = mapped_column(String(8), default="edge")
    """``edge`` for cameras from an agent's config file, ``ui`` for onboarded ones."""
    host: Mapped[str] = mapped_column(String(128), default="")
    rtsp_port: Mapped[int] = mapped_column(Integer, default=554)
    http_port: Mapped[int] = mapped_column(Integer, default=80)
    channel: Mapped[int] = mapped_column(Integer, default=1)
    credentials_env: Mapped[str] = mapped_column(String(64), default="DAHUA")
    """Start of the names its user name and password are kept under (``api.edgeconf``);
    never a credential. So are the two stream address names below."""
    sub_url_env: Mapped[str] = mapped_column(String(64), default="")
    main_url_env: Mapped[str] = mapped_column(String(64), default="")
    main_stream: Mapped[str] = mapped_column(String(16), default="always")
    device_id: Mapped[str] = mapped_column(String(256), default="")
    """SDM device ID of a Nest camera, or Ring's number for a Ring camera; not a secret."""
    video_id: Mapped[str] = mapped_column(String(16), default="")
    """Video ID of a YouTube live stream, the ``v=`` part of its watch URL; public."""
    max_height: Mapped[int] = mapped_column(Integer, default=1080)
    """Tallest YouTube rendition the edge reads, in pixels."""
    page: Mapped[str] = mapped_column(String(200), default="")
    """Path of an EarthCam camera's page under www.earthcam.com; public."""
    cam: Mapped[str] = mapped_column(String(64), default="")
    """An EarthCam camera's name on its page, the ``?cam=`` of its link; public."""
    settings: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    """Extra per-camera edge settings (zones, alpr, detection) as the edge config holds them."""
    face_cluster_unknowns: Mapped[bool] = mapped_column(Boolean, default=False)
    """Keep embeddings of unenrolled faces so repeat visitors group under an auto identity.

    Off by default: the design keeps unknown-face embeddings transient. The
    owner turns it on per camera; auto identities carry a retention.
    """
    details_from_ui: Mapped[bool] = mapped_column(Boolean, default=False)
    """Name and location of an edge camera were edited in the UI; heartbeats keep them."""
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    """Set once an admin deleted the camera: not listed or run, kept for its sightings."""
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    @property
    def police_runs(self) -> bool:
        """Whether the edge runs police detection on this camera, not only whether it is asked.

        An edge camera's heartbeat reports what runs. A UI camera's row holds
        the checkbox, and the edge turns a ticked box off by itself on a camera
        that cannot run it (see ``CameraConfig`` in ``edge/config.py``): one
        with detection off, or one whose police stream is the main stream while
        the main stream is opened only on demand.
        """
        if not self.analytics_police or self.source != "ui":
            return self.analytics_police
        settings = dict(self.settings or {})
        detection = settings.get("detection")
        police = settings.get("police")
        detection_on = (
            not isinstance(detection, dict) or detection.get("enabled", True) is not False
        )
        stream = police.get("stream", "main") if isinstance(police, dict) else "main"
        return detection_on and not (stream == "main" and self.main_stream != "always")

    def edge_config(self) -> dict[str, object]:
        """The camera as an entry of the edge config file, secrets by variable name only."""
        analytics: dict[str, bool] = {"alpr": self.analytics_alpr, "face": self.analytics_face}
        if not self.analytics_police:
            # Left out when on, so the edge's own default applies: on, but off by itself
            # on a camera that cannot run it rather than refusing the camera.
            analytics["police"] = False
        base: dict[str, object] = {
            "id": self.id,
            "name": self.name,
            "adapter": self.adapter or "dahua",
            "location": {"description": self.location, "lat": self.lat, "lon": self.lon},
            "retention_days": self.retention_days,
            "main_stream": self.main_stream,
            "analytics": analytics,
            **dict(self.settings or {}),
        }
        adapter = self.adapter or "dahua"
        if adapter == "dahua":
            base.update(
                host=self.host,
                rtsp_port=self.rtsp_port,
                http_port=self.http_port,
                channel=self.channel,
                credentials_env=self.credentials_env,
            )
        elif adapter in ("nest", "ring"):
            base.update(device_id=self.device_id)
        elif adapter == "youtube":
            base.update(video_id=self.video_id, max_height=self.max_height)
        elif adapter == "earthcam":
            base.update(page=self.page, cam=self.cam)
        else:
            base.update(sub_url_env=self.sub_url_env, main_url_env=self.main_url_env or None)
        return base


class DeletedCamera(Base):
    """The id of a camera an admin deleted, kept so the edge cannot bring it back.

    A heartbeat or a late sighting would otherwise register the camera again,
    enabled. Onboarding a camera with the same id clears the entry. The
    camera's own row stays, marked ``deleted_at``, for the sightings it made.
    """

    __tablename__ = "deleted_camera"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    agent_id: Mapped[str | None] = mapped_column(ForeignKey("agent.id", ondelete="SET NULL"))
    """The agent the camera ran on; the entry binds that agent only, or every agent if unset."""
    deleted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Event(Base):
    """One tracked object passing a camera."""

    __tablename__ = "event"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("camera.id", ondelete="CASCADE"))
    track_id: Mapped[int] = mapped_column(Integer, default=0)
    kind: Mapped[str] = mapped_column(String(16))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    stream: Mapped[str] = mapped_column(String(8), default="")
    frame_seq: Mapped[int] = mapped_column(Integer, default=0)
    hits: Mapped[int] = mapped_column(Integer, default=0)
    crop_s3_key: Mapped[str | None] = mapped_column(String(256))
    frame_s3_key: Mapped[str | None] = mapped_column(String(256))
    annotated_s3_key: Mapped[str | None] = mapped_column(String(256))
    more_s3_keys: Mapped[dict[str, str]] = mapped_column(JSON, default=dict, server_default="{}")
    """Further pictures of the same pass, by file name (``vehicle-2.jpg``): the other
    views the edge kept of a police vehicle, best first by name."""
    model_versions: Mapped[dict[str, str]] = mapped_column(JSON)
    thresholds: Mapped[dict[str, float]] = mapped_column(JSON)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    camera: Mapped[Camera] = relationship(lazy="joined")
    plate: Mapped[PlateRead | None] = relationship(
        back_populates="event", lazy="joined", cascade="all, delete-orphan", uselist=False
    )
    hotlist_hits: Mapped[list[HotlistHit]] = relationship(
        back_populates="event", lazy="selectin", cascade="all, delete-orphan"
    )
    face: Mapped[FaceMatch | None] = relationship(
        back_populates="event", lazy="joined", cascade="all, delete-orphan", uselist=False
    )
    police: Mapped[PoliceMatch | None] = relationship(
        back_populates="event", lazy="joined", cascade="all, delete-orphan", uselist=False
    )
    labels: Mapped[list[Label]] = relationship(
        back_populates="event",
        lazy="selectin",
        cascade="all, delete-orphan",
        order_by="Label.id.desc()",
    )
    tags: Mapped[list[Tag]] = relationship(
        lazy="selectin", cascade="all, delete-orphan", order_by="Tag.name"
    )

    @property
    def label(self) -> Label | None:
        """The latest verdict, if any."""
        return self.labels[0] if self.labels else None

    @property
    def s3_keys(self) -> list[str]:
        """Every object stored for the event; what deleting it must remove."""
        own = (self.crop_s3_key, self.frame_s3_key, self.annotated_s3_key)
        return [k for k in own if k] + list((self.more_s3_keys or {}).values())


class PlateRead(Base):
    """The plate read attached to a vehicle event."""

    __tablename__ = "plate_read"

    event_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("event.id", ondelete="CASCADE"), primary_key=True
    )
    text: Mapped[str] = mapped_column(String(16))
    normalized: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float)
    per_char_conf: Mapped[list[float]] = mapped_column(JSON)
    reads: Mapped[list[dict[str, object]]] = mapped_column(JSON)
    region_hint: Mapped[str | None] = mapped_column(String(8))

    event: Mapped[Event] = relationship(back_populates="plate")


class HotlistHit(Base):
    """A plate event that matched a hot list on the edge."""

    __tablename__ = "hotlist_hit"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("event.id", ondelete="CASCADE"))
    hotlist: Mapped[str] = mapped_column(String(64))
    plate: Mapped[str] = mapped_column(String(32))
    matched_normalized: Mapped[str] = mapped_column(String(16))
    note: Mapped[str] = mapped_column(String(256), default="")
    channels: Mapped[list[str]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    event: Mapped[Event] = relationship(back_populates="hotlist_hits")


class PoliceMatch(Base):
    """The verdict that an event shows police: a vehicle, a person, or a person's face.

    ``subject`` says which. What follows describes a vehicle; a ``person``
    verdict (on an ``officer`` event) has reason ``markings`` for a word
    read on the person's clothing or gear, or ``uniform``, ``tactical`` or
    ``badge`` when only how they are dressed decided, and a ``face`` verdict
    (on a face sighting) repeats the verdict on the person the face was
    found on. Neither says who the person is.

    ``reason`` is ``markings`` when the edge read a configured word (NOPD,
    POLICE, SHERIFF, OPSO) on it, ``lights`` when it saw only flashing blue
    lights, and ``plate`` when neither was seen but the sighting's plate is
    one an admin tagged ``police`` (set here, not by the edge; see
    ``api.police``). ``lsp_plate`` and ``public_plate`` are a plate the edge
    read as a State Police or a public plate, and ``fop_plate``,
    ``officer_plate``, ``retired_plate``, ``fallen_plate`` and ``k9_plate``
    one of the prestige plates for police officers and their supporters
    (``vision.govplates.OFFICER_PLATES``), with the legend as the
    marking and the lines read on the plate in ``reads``. Nothing else
    makes one. ``appearance`` is on sightings
    from edges older than 2026-12-07, which let the appearance encoder's
    look-alike score decide. Make and model are not recognised; ``vehicle``
    carries the detector's label (car, truck) as context.
    """

    __tablename__ = "police_match"

    event_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("event.id", ondelete="CASCADE"), primary_key=True
    )
    score: Mapped[float] = mapped_column(Float)
    reason: Mapped[str] = mapped_column(String(16))
    markings: Mapped[list[str]] = mapped_column(JSON)
    """Distinct configured words read on the vehicle."""
    reads: Mapped[list[dict[str, object]]] = mapped_column(JSON)
    """Every text line read on the vehicle, with its confidence."""
    lights: Mapped[dict[str, object]] = mapped_column(JSON)
    """``blue_peak``, ``red_peak``, ``samples``, ``lit`` and ``flashing``; see ``vision.police``."""
    appearance: Mapped[dict[str, object] | None] = mapped_column(JSON, nullable=True)
    """``score``, ``peak``, ``samples``, ``matched`` when the appearance signal ran; else null."""
    vehicle: Mapped[dict[str, object]] = mapped_column(JSON)
    """The detector's ``label``, ``confidence`` and ``box`` for the vehicle, or for the
    person of a ``person`` verdict."""
    subject: Mapped[str] = mapped_column(String(8), default="vehicle")
    """``vehicle``, ``person`` or ``face``."""
    looks: Mapped[dict[str, dict[str, object]] | None] = mapped_column(JSON, nullable=True)
    """Per look (``uniform``, ``tactical``, ``badge``): ``score``, ``peak``, ``samples`` and
    ``matched``, when the looks signal ran on the person; else null."""
    person_event_id: Mapped[uuid.UUID | None] = mapped_column(nullable=True)
    """On a ``face`` verdict, the ``officer`` event with the evidence. Not a foreign key:
    the two events arrive in either order and are deleted separately."""
    tag_added: Mapped[bool] = mapped_column(Boolean, default=False)
    """For the plate reasons: the verdict tagged the sighting ``police``, so taking it off
    takes that tag too. False when the sighting already carried the tag (an admin's)."""
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    event: Mapped[Event] = relationship(back_populates="police")


class FaceAlert(Base):
    """An alert owed for a face hot list hit: the worker matched a face to a listed person.

    The worker writes the row (``api.facealerts.record``). The edge that runs
    the sighting's camera reads it at its next heartbeat, sends it through
    its own alert channels and says so, which sets ``sent_at``
    (``api.facealerts.pending``, ``acknowledge``). The list and the person
    are read when it is sent, not kept here.
    """

    __tablename__ = "face_alert"

    event_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("event.id", ondelete="CASCADE"), primary_key=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    """When an edge said it had queued the alert; ``None`` while it is owed."""


class Label(Base):
    """An operator's verdict on an event's plate read."""

    __tablename__ = "label"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("event.id", ondelete="CASCADE"))
    verdict: Mapped[str] = mapped_column(String(16))
    true_text: Mapped[str] = mapped_column(String(16), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    event: Mapped[Event] = relationship(back_populates="labels")


class PlateRule(Base):
    """An operator's decision about a plate: hide it, watch it, or call it an error.

    ``ignore`` hides the plate from listings and tells the edge to drop
    future reads; ``hotlist`` adds it to a named hot list on the edge;
    ``error`` marks its sightings as OCR mistakes and hides it from listings.
    """

    __tablename__ = "plate_rule"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String(8))
    normalized: Mapped[str] = mapped_column(String(16))
    plate: Mapped[str] = mapped_column(String(32), default="")
    hotlist: Mapped[str] = mapped_column(String(64), default="")
    note: Mapped[str] = mapped_column(String(256), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Identity(Base):
    """A person the gallery knows: enrolled by an operator, or grouped automatically."""

    __tablename__ = "identity"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    first_name: Mapped[str] = mapped_column(String(64), default="")
    last_name: Mapped[str] = mapped_column(String(64), default="")
    phone: Mapped[str] = mapped_column(String(32), default="")
    email: Mapped[str] = mapped_column(String(128), default="")
    job: Mapped[str] = mapped_column(String(128), default="")
    nicknames: Mapped[str] = mapped_column(String(256), default="")
    """Other names this person goes by, comma separated."""
    kind: Mapped[str] = mapped_column(String(8), default="auto")
    """``enrolled`` from photos with consent, ``auto`` grouped from sightings."""
    hidden: Mapped[bool] = mapped_column(Boolean, default=False)
    """Every sighting of this person, now and later, is kept off the timelines."""
    hotlist: Mapped[str] = mapped_column(String(64), default="", server_default="")
    """The face hot list this person is on; empty for none. Their face sightings are
    listed for admins as hot list hits (``api.queries.face_hits``) and for nobody else."""
    notes: Mapped[str] = mapped_column(Text, default="")
    consent_note: Mapped[str] = mapped_column(String(256), default="")
    enroll_note: Mapped[str] = mapped_column(String(256), default="")
    """Why the worker last refused a photo for this identity (a child's face, or none
    found); shown on its page, cleared when more photos are sent."""
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    """Auto identities expire with their embeddings; enrolled ones have no expiry.
    One on a face hot list is not deleted while it is listed, whatever this date
    (``worker.face.purge_expired_identities``)."""

    embeddings: Mapped[list[Embedding]] = relationship(
        back_populates="identity", lazy="selectin", cascade="all, delete-orphan"
    )
    matches: Mapped[list[FaceMatch]] = relationship(back_populates="identity", lazy="select")
    tags: Mapped[list[Tag]] = relationship(
        lazy="selectin", cascade="all, delete-orphan", order_by="Tag.name"
    )

    @property
    def name(self) -> str:
        """Full name, possibly empty."""
        return " ".join(part for part in (self.first_name, self.last_name) if part).strip()

    @property
    def label(self) -> str:
        """Name to show: the full name, or an anonymous handle."""
        return self.name or f"Unknown {str(self.id)[-4:].upper()}"


class Embedding(Base):
    """One 512-float ArcFace vector belonging to an identity."""

    __tablename__ = "embedding"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    identity_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("identity.id", ondelete="CASCADE"))
    vector: Mapped[list[float]] = mapped_column(Vector(512))
    source: Mapped[str] = mapped_column(String(8))
    """``enroll`` (uploaded photo) or ``event`` (a sighting's crop)."""
    source_key: Mapped[str] = mapped_column(String(256), default="")
    model_version: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    age_checked: Mapped[bool] = mapped_column(Boolean, default=False)
    """The face it was made from was checked for a child's (``api.facefilter``). Uploaded
    photos from before that check are read again by the worker."""

    identity: Mapped[Identity] = relationship(back_populates="embeddings")


class FaceMatch(Base):
    """The worker's verdict on a person event's face crop."""

    __tablename__ = "face_match"

    event_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("event.id", ondelete="CASCADE"), primary_key=True
    )
    identity_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("identity.id", ondelete="SET NULL")
    )
    similarity: Mapped[float | None] = mapped_column(Float)
    threshold_used: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(64))
    bbox: Mapped[dict[str, int]] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(16), default="pending")
    """``pending`` until the worker runs, then ``matched``, ``unknown``, ``new``, ``no_face``
    or ``low_quality`` (a face was found but is too unclear to match)."""
    hidden: Mapped[bool] = mapped_column(Boolean, default=False)
    """This one sighting is kept off the timelines (the person may still be shown)."""
    quality_reason: Mapped[str | None] = mapped_column(String(16))
    """Why the picture is excluded (``small``, ``blurry``, ``unclear``, ``no_face``, or
    ``child`` when the face looks younger than ``FaceFilter.min_age``); ``None`` when
    it is not. An excluded face is kept off the timelines
    and the identities page, and is listed for review at ``/faces/excluded``."""
    quality: Mapped[dict[str, float | None]] = mapped_column(JSON, default=dict)
    """What the quality filter measured: ``side``, ``sharpness`` and, once embedded,
    ``embedding`` and ``age`` (estimated years; ``None`` if no face was found to
    estimate it from). Empty for faces handled before the filter existed."""
    quality_override: Mapped[bool] = mapped_column(Boolean, default=False)
    """An admin put this face back on the timeline; the quality limits leave it alone."""
    age_override: Mapped[bool] = mapped_column(Boolean, default=False)
    """An admin put back a face excluded as a child's: the age check leaves it alone.
    Kept apart from ``quality_override``, which attaching by hand also sets."""
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    event: Mapped[Event] = relationship(back_populates="face")
    identity: Mapped[Identity | None] = relationship(back_populates="matches", lazy="joined")


class FaceFilter(Base):
    """The quality limits a face picture must clear; one row, edited at ``/faces/excluded``.

    A limit of 0 turns that check off. The defaults were set on 73 crops
    from one camera (``docs/DECISIONS.md``) and err towards keeping a face.
    """

    __tablename__ = "face_filter"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    min_side: Mapped[int] = mapped_column(Integer, default=64)
    """Shorter side of the uploaded crop in pixels; the face is about 0.6 of it."""
    min_sharpness: Mapped[float] = mapped_column(Float, default=140.0)
    """See ``vision.facequality``."""
    nest_min_sharpness: Mapped[float] = mapped_column(Float, default=60.0)
    """``min_sharpness`` for Nest cameras, whose WebRTC frames are softer.

    Daylight faces from the Backyard Nest measured 34 to 65 where the Dahua's
    clear faces score over 200, so the general limit hid every Nest sighting.
    """
    earthcam_min_sharpness: Mapped[float] = mapped_column(Float, default=40.0)
    """``min_sharpness`` for EarthCam cameras, whose compressed public streams are softer.

    Faces kept from an EarthCam camera measured a median of about 26, and nine
    in ten scored under 65, so the general limit hid nearly every one.
    """
    min_embedding: Mapped[float] = mapped_column(Float, default=16.0)
    """Embedding length (see ``FaceEmbedder.embed_scored``) below which a face is too
    unclear, usually turned away or covered, to match or group."""
    exclude_no_face: Mapped[bool] = mapped_column(Boolean, default=True)
    """Also exclude crops in which the worker finds no face at all."""
    min_age: Mapped[int] = mapped_column(Integer, default=18)
    """Youngest estimated age a face may have; a younger one is taken to be a child's.

    Applies even with the quality filter off, and to faces attached to an
    identity: a child's face is detached and its exemplar dropped. 0 turns
    it off. The estimate (``vision.faces``) is good to some years.
    """
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Tag(Base):
    """A free-form label on exactly one picture (event), identity, or plate."""

    __tablename__ = "tag"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(48))
    event_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("event.id", ondelete="CASCADE"))
    identity_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("identity.id", ondelete="CASCADE")
    )
    plate: Mapped[str | None] = mapped_column(String(16))
    """Normalized plate text, like plate rules."""
    auto: Mapped[bool] = mapped_column(Boolean, default=False)
    """A police verdict put this tag here, not an admin; only such a tag is taken
    off again when the verdict is (``api.police``)."""
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class User(Base):
    """A person who signs in to the UI.

    ``admin`` may change anything; ``user`` is signed in but, for now, may
    only view, as may visitors who are not signed in.
    """

    __tablename__ = "app_user"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(String(256))
    """Argon2id hash; the password itself is never stored."""
    role: Mapped[str] = mapped_column(String(16), default="user")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    sessions: Mapped[list[UserSession]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )


class UserSession(Base):
    """A signed-in browser; the cookie holds a random token, the table its SHA-256."""

    __tablename__ = "user_session"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("app_user.id", ondelete="CASCADE"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    user: Mapped[User] = relationship(back_populates="sessions", lazy="joined")
