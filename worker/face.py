"""Face worker: embed crops, match against the gallery, group unknowns when allowed.

Run as ``python -m worker.face``. For each ``face.match`` job the worker
downloads the crop, embeds it, finds the nearest identity by cosine
similarity in pgvector, and writes a ``face_match``. If nothing clears the
threshold the embedding is discarded, unless the camera has
``face_cluster_unknowns`` on, in which case a new auto identity is created
with that embedding and a retention. ``face.enroll`` jobs embed uploaded
photos into an enrolled identity. A sighting matched to a person on a
face hot list is owed an alert, which the worker records for the camera's
edge to send (``api.facealerts``); the worker itself sends nothing.

Before any of that the crop goes through the quality filter. A picture
that is too small or too blurred (``vision.facequality``) is not embedded;
one in which no face is found, or whose embedding is too short to trust,
is not matched. Such a face is excluded: kept off the timelines and out of
the gallery, and listed with its measurements at ``/faces/excluded``, where
an admin sets the limits (the ``face_filter`` row, read for every job).
A face whose estimated age is under the youngest age allowed is excluded
the same way, as a child's, and is never matched, grouped or enrolled.

Between jobs, every ``FACE_MERGE_INTERVAL_S``, the worker goes back over
what it left apart (``FaceJobs.consolidate``): sightings in which it found
no face are tried again, unattached faces from before the filter are
measured, faces seen before the age check get an age (and a child's is
taken out of its identity), and unnamed auto identities that have come to look like another
identity are folded into it.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import boto3
import numpy as np
from numpy.typing import NDArray
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from api import facealerts, facefilter, police, police_recheck, queries
from api.db import make_engine, make_session_factory
from api.models import Camera, Embedding, Event, FaceMatch, Identity
from api.settings import Settings
from api.storage import Storage
from vision import facequality
from vision.faces import FaceEmbedder, InsightFaceBackend
from vision.image import Frame, decode_jpeg

log = logging.getLogger(__name__)

MAX_EXEMPLARS = 10
"""Embeddings kept per identity from sightings; enrollment photos are always kept."""


@dataclass(frozen=True)
class MatchResult:
    """What a job did."""

    status: str
    identity_id: uuid.UUID | None
    similarity: float | None


@dataclass(frozen=True)
class ConsolidateResult:
    """What one pass over the unmatched faces and the identities did."""

    retried: int
    """Sightings without a face that were embedded again."""
    recovered: int
    """Of those, how many now have an embedding (matched, grouped or left unknown)."""
    merged: int
    """Identities folded into another."""
    excluded: int = 0
    """Older unattached faces the quality filter measured and excluded."""
    children: int = 0
    """Older faces whose estimated age showed them to be children's, now excluded."""


class RetryLater(Exception):  # noqa: N818 - a signal, not an error condition
    """The job's row is not there yet; leave the message on the queue."""


class FaceJobs:
    """Job handlers, independent of the queue so tests can call them directly.

    Args:
        sessions: Session factory.
        storage: S3 wrapper.
        embedder: Embeds crops.
        threshold: Cosine similarity needed for a match.
        unknown_retention_days: Lifetime of auto identities without a new sighting.
        merge_threshold: Cosine similarity of two identities' mean embeddings
            at which ``merge_similar`` folds one into the other.
    """

    def __init__(
        self,
        sessions: sessionmaker[Session],
        storage: Storage,
        embedder: FaceEmbedder,
        *,
        threshold: float = 0.45,
        unknown_retention_days: int = 7,
        merge_threshold: float = 0.5,
    ) -> None:
        self._sessions = sessions
        self._storage = storage
        self._embedder = embedder
        self.threshold = threshold
        self.unknown_retention = timedelta(days=unknown_retention_days)
        self.merge_threshold = merge_threshold
        self._retried: set[uuid.UUID] = set()
        self._unreadable: set[uuid.UUID] = set()
        self._ageless: set[uuid.UUID] = set()
        self._unreadable_photos: set[int] = set()

    def handle(self, job: dict[str, Any]) -> MatchResult | None:
        """Dispatch one job by its ``type``."""
        kind = job.get("type")
        if kind == "face.match":
            return self.match(uuid.UUID(str(job["event_id"])), str(job["key"]))
        if kind == "face.enroll":
            self.enroll(
                uuid.UUID(str(job["identity_id"])),
                str(job["key"]),
                source=str(job.get("source", "enroll")),
            )
            return None
        log.warning("unknown job type", extra={"type": kind})
        return None

    def _crop(self, key: str) -> Frame | None:
        try:
            return decode_jpeg(self._storage.get(key))
        except ValueError, Exception:  # pylint: disable=broad-exception-caught
            # A missing or corrupt object is a permanent failure for this job.
            log.exception("could not read face crop", extra={"key": key})
            return None

    @staticmethod
    def _exclude(
        session: Session, match: FaceMatch, status: str, reason: str | None
    ) -> MatchResult:
        """Record a face that is not matched; ``reason`` set keeps it off the timelines too."""
        match.status = status
        match.quality_reason = reason
        session.commit()
        log.info(
            "face not matched",
            extra={
                "event_id": str(match.event_id),
                "status": status,
                "reason": reason,
                **match.quality,
            },
        )
        return MatchResult(status, None, None)

    def _admit(
        self, session: Session, match: FaceMatch, key: str
    ) -> NDArray[np.float32] | MatchResult:
        """Put a crop through the quality filter and embed it.

        Returns:
            The embedding to match, or the verdict on a face that is not matched.
        """
        limits = facefilter.face_filter(session)
        adapter = facefilter.event_adapter(session, match.event_id)
        image = self._crop(key)
        if image is not None:
            measured = facequality.measure(image)
            match.quality = {"side": measured.side, "sharpness": round(measured.sharpness, 1)}
            reason = facefilter.quality_verdict(limits, "pending", match.quality, adapter=adapter)
            if reason is not None:
                # Too small or too blurred to be worth a model's time.
                return self._exclude(session, match, "low_quality", reason)
        reading = None if image is None else self._embedder.read(image)
        if reading is None:
            reason = facefilter.quality_verdict(limits, "no_face", match.quality, adapter=adapter)
            return self._exclude(session, match, "no_face", reason)
        match.quality = {**match.quality, "embedding": round(reading.length, 1)}
        if reading.age is not None:
            match.quality["age"] = _rounded(reading.age)
        reason = facefilter.quality_verdict(limits, "pending", match.quality, adapter=adapter)
        if reason is not None:
            # A short vector matches strangers as readily as the same person,
            # and a child's face is not to be kept at all: either way it is
            # neither compared with the gallery nor kept.
            return self._exclude(session, match, "low_quality", reason)
        match.quality_reason = None
        return reading.vector

    def match(self, event_id: uuid.UUID, key: str) -> MatchResult:
        """Embed a sighting's crop and match it; idempotent on the event."""
        with self._sessions() as session:
            match = session.get(FaceMatch, event_id)
            if match is None:
                log.info(
                    "face_match row not committed yet, retrying later",
                    extra={"event_id": str(event_id)},
                )
                raise RetryLater(str(event_id))
            if match.status not in ("pending", "no_face"):
                return MatchResult(match.status, match.identity_id, match.similarity)
            match.model_version = self._embedder.model_version
            match.threshold_used = self.threshold
            vector = self._admit(session, match, key)
            if isinstance(vector, MatchResult):
                return vector
            nearest = self._nearest(session, vector)
            event = session.get(Event, event_id)
            now = datetime.now(tz=UTC)
            if nearest is not None and nearest[1] >= self.threshold:
                identity, similarity = nearest
                match.identity_id = identity.id
                match.similarity = similarity
                match.status = "matched"
                self._refresh(identity, vector, key, now, similarity)
                # A face the edge judged police tags the person it is matched to.
                police.sync_identity(session, identity.id)
                # Someone on a face hot list: the camera's edge is owed an alert to send.
                owed = event is not None and facealerts.record(session, event, identity, now)
                session.commit()
                log.info(
                    "face matched",
                    extra={
                        "event_id": str(event_id),
                        "identity_id": str(identity.id),
                        "similarity": round(similarity, 3),
                        "hot_list_alert": owed,
                    },
                )
                return MatchResult("matched", identity.id, similarity)
            camera = session.get(Camera, event.camera_id) if event is not None else None
            if camera is not None and camera.face_cluster_unknowns:
                identity = Identity(
                    id=uuid.uuid7(), kind="auto", expires_at=now + self.unknown_retention
                )
                session.add(identity)
                session.flush()
                session.add(
                    Embedding(
                        identity_id=identity.id,
                        vector=vector.tolist(),
                        source="event",
                        source_key=key,
                        model_version=self._embedder.model_version,
                        expires_at=now + self.unknown_retention,
                    )
                )
                match.identity_id = identity.id
                match.similarity = None if nearest is None else nearest[1]
                match.status = "new"
                police.sync_identity(session, identity.id)
                session.commit()
                log.info(
                    "new auto identity",
                    extra={"event_id": str(event_id), "identity_id": str(identity.id)},
                )
                return MatchResult("new", identity.id, match.similarity)
            # Unknown and clustering is off: the embedding is dropped here, as the design requires.
            match.similarity = None if nearest is None else nearest[1]
            match.status = "unknown"
            session.commit()
            log.info("face unknown, embedding discarded", extra={"event_id": str(event_id)})
            return MatchResult("unknown", None, match.similarity)

    def enroll(self, identity_id: uuid.UUID, key: str, source: str = "enroll") -> bool:
        """Embed a photo (or a sighting's crop) into an identity; idempotent on the key."""
        with self._sessions() as session:
            identity = session.get(Identity, identity_id)
            if identity is None:
                log.warning(
                    "enroll job for unknown identity", extra={"identity_id": str(identity_id)}
                )
                return False
            if any(e.source_key == key for e in identity.embeddings):
                return True
            image = self._crop(key)
            reading = None if image is None else self._embedder.read(image)
            if reading is None:
                log.warning(
                    "no face in enrollment photo",
                    extra={"identity_id": str(identity_id), "key": key},
                )
                identity.enroll_note = "A photo was not used: no face was found in it."
                session.commit()
                return False
            if self._refuse_child(session, identity, key, source, reading.age):
                if source != "event":
                    self._discard_photo(key)
                return False
            session.add(
                Embedding(
                    identity_id=identity.id,
                    vector=reading.vector.tolist(),
                    age_checked=True,
                    source="event" if source == "event" else "enroll",
                    source_key=key,
                    model_version=self._embedder.model_version,
                    expires_at=None,
                )
            )
            session.commit()
            log.info("exemplar embedded", extra={"identity_id": str(identity_id), "source": source})
            return True

    @staticmethod
    def _refuse_child(
        session: Session, identity: Identity, key: str, source: str, age: float | None
    ) -> bool:
        """Refuse an exemplar whose face looks like a child's, and say so on the identity.

        A sighting an admin put back after the age check caught it
        (``FaceMatch.age_override``) is enrolled whatever its age.
        """
        if source == "event":
            overridden = session.scalar(
                select(FaceMatch.age_override)
                .join(Event, Event.id == FaceMatch.event_id)
                .where(Event.crop_s3_key == key)
            )
            if overridden:
                return False
        limits = facefilter.face_filter(session)
        if not facefilter.is_child(limits, {"age": age}):
            return False
        log.warning(
            "enrollment photo looks like a child's, not enrolled",
            extra={"identity_id": str(identity.id), "key": key, "age": age},
        )
        identity.enroll_note = (
            f"A photo was not used: the face in it looks like a child's (age about "
            f"{age:.0f}, youngest allowed {limits.min_age})."
        )
        session.commit()
        return True

    def _discard_photo(self, key: str) -> None:
        """Delete an uploaded photo refused as a child's: it is not to be kept.

        Nothing in the database points at it once its exemplar is refused or
        dropped, so nothing else would ever delete it. A sighting's crop is
        not passed here; it goes with its event's retention.
        """
        try:
            self._storage.delete([key])
        except Exception:  # pylint: disable=broad-exception-caught
            # The exemplar is already out of the gallery; a pass must not fail on this.
            log.exception("could not delete a refused enrollment photo", extra={"key": key})

    def consolidate(self, now: datetime | None = None) -> ConsolidateResult:
        """Go back over unmatched faces and near-duplicate identities; safe to repeat."""
        retried, recovered = self.retry_unmatched(now)
        excluded = self.screen_unmeasured()
        children = self.screen_ages() + self.screen_enrollments()
        merged = self.merge_similar()
        if retried or merged or excluded or children:
            log.info(
                "faces consolidated",
                extra={
                    "retried": retried,
                    "recovered": recovered,
                    "merged": merged,
                    "excluded": excluded,
                    "children": children,
                },
            )
        return ConsolidateResult(retried, recovered, merged, excluded, children)

    def screen_ages(self, limit: int = 200) -> int:
        """Estimate the age of faces seen before the age check, and exclude children's.

        Every shown face without an estimate, attached to an identity or not,
        is read again from its crop. One that looks younger than the youngest
        age allowed is excluded and, if attached, taken out of its identity
        with the exemplars made from it (``facefilter.exclude_child``). A face
        in which no face is found now keeps an age of ``None`` and is not
        read again; one in which a face is found but no age comes back is
        left unstamped, to be read by a later worker. At most ``limit`` crops
        are read per pass, newest first.

        Returns:
            How many faces were excluded as children's.
        """
        if not self._embedder.estimates_age:
            return 0
        with self._sessions() as session:
            if not facefilter.face_filter(session).min_age:
                return 0
            todo = [
                (event_id, key)
                for event_id, key in facefilter.unaged_faces(session, limit=limit)
                if event_id not in self._unreadable and event_id not in self._ageless
            ]
        children = 0
        for event_id, key in todo:
            image = self._crop(key)
            if image is None:
                self._unreadable.add(event_id)
                continue
            reading = self._embedder.read(image)
            if reading is not None and reading.age is None:
                self._ageless.add(event_id)  # a face, but no age: not marked as done
                continue
            with self._sessions() as session:
                match = session.get(FaceMatch, event_id)
                if match is None or match.quality_reason is not None:
                    continue
                match.quality = {
                    **(match.quality or {}),
                    "age": None if reading is None else _rounded(reading.age),
                }
                if facefilter.is_child(facefilter.face_filter(session), match.quality):
                    facefilter.exclude_child(session, match, key)
                    children += 1
                    log.info(
                        "face looks like a child's, excluded",
                        extra={"event_id": str(event_id), "age": match.quality["age"]},
                    )
                session.commit()
        return children

    def screen_unmeasured(self, limit: int = 200) -> int:
        """Bring faces from before the quality filter, or a change of its limits, under it.

        Unattached faces that were never measured are measured from their
        crops (size and sharpness only; their embeddings were discarded) and
        excluded if they fail. Faces a change of limits let back in
        (``facefilter.rescreen_faces``) are matched, in case the job the API
        queued for them was lost; that, and the age limit, apply with the
        quality filter off too. Faces attached to an identity are never
        measured. At most ``limit`` crops are read per pass, newest first.

        Returns:
            How many faces were excluded.
        """
        excluded = 0
        with self._sessions() as session:
            # The age limit and a lost re-match apply with the quality filter off too.
            enabled = facefilter.face_filter(session).enabled
            requeued = facefilter.rescreen_faces(session)
            requeued += [
                (event_id, str(key))
                for event_id, key in session.execute(
                    select(FaceMatch.event_id, Event.crop_s3_key)
                    .join(Event, Event.id == FaceMatch.event_id)
                    .where(
                        FaceMatch.status == "pending",
                        FaceMatch.quality_reason.is_not(None),
                        Event.crop_s3_key.is_not(None),
                    )
                )
            ]
            session.commit()
            todo = [
                (event_id, key)
                for event_id, key in (
                    facefilter.unmeasured_faces(session, limit=limit) if enabled else []
                )
                if event_id not in self._unreadable
            ]
        for event_id, key in dict.fromkeys(requeued):
            self.match(event_id, key)
        for event_id, key in todo:
            image = self._crop(key)
            if image is None:
                self._unreadable.add(event_id)
                continue
            measured = facequality.measure(image)
            with self._sessions() as session:
                match = session.get(FaceMatch, event_id)
                if match is None or match.identity_id is not None or match.quality_override:
                    continue
                match.quality = {"side": measured.side, "sharpness": round(measured.sharpness, 1)}
                match.quality_reason = facefilter.quality_verdict(
                    facefilter.face_filter(session),
                    match.status,
                    match.quality,
                    adapter=facefilter.event_adapter(session, event_id),
                )
                excluded += match.quality_reason is not None
                session.commit()
        return excluded

    def screen_enrollments(self, limit: int = 50) -> int:
        """Check uploaded exemplar photos from before the age check, and drop children's.

        Each photo is read from storage; an exemplar whose face looks like a
        child's is deleted, with its photo, and the identity's page says why. A photo that
        cannot be read, or gives no age, is tried again by a later worker.

        Returns:
            How many exemplars were deleted.
        """
        if not self._embedder.estimates_age:
            return 0
        with self._sessions() as session:
            if not facefilter.face_filter(session).min_age:
                return 0
            todo = [
                (embedding_id, key)
                for embedding_id, key in facefilter.unchecked_enrollments(session, limit=limit)
                if embedding_id not in self._unreadable_photos
            ]
        dropped = 0
        for embedding_id, key in todo:
            image = self._crop(key)
            reading = None if image is None else self._embedder.read(image)
            if image is None or (reading is not None and reading.age is None):
                self._unreadable_photos.add(embedding_id)
                continue
            with self._sessions() as session:
                embedding = session.get(Embedding, embedding_id)
                if embedding is None:
                    continue
                identity = embedding.identity
                age = None if reading is None else reading.age
                refused = self._refuse_child(session, identity, key, "enroll", age)
                if refused:
                    session.delete(embedding)
                    dropped += 1
                else:
                    embedding.age_checked = True
                session.commit()
            if refused:
                self._discard_photo(key)
        return dropped

    def retry_unmatched(self, now: datetime | None = None) -> tuple[int, int]:
        """Match again the recent sightings in which no face was found.

        A crop can fail for a passing reason (the object was not readable
        yet) or because an older worker could not find the face in it. Each
        sighting is tried once per worker process, oldest first, and only
        while an auto identity made from it could still be alive. Sightings
        that an operator detached, or whose identity was deleted or expired,
        are left alone.

        Returns:
            How many were tried and how many of those now have an embedding.
        """
        since = (now or datetime.now(tz=UTC)) - self.unknown_retention
        with self._sessions() as session:
            rows = session.execute(
                select(FaceMatch.event_id, Event.crop_s3_key)
                .join(Event, Event.id == FaceMatch.event_id)
                .where(
                    FaceMatch.identity_id.is_(None),
                    FaceMatch.status == "no_face",
                    Event.crop_s3_key.is_not(None),
                    Event.started_at >= since,
                )
                .order_by(Event.started_at)
            ).all()
        retried = recovered = 0
        for event_id, key in rows:
            if event_id in self._retried:
                continue
            self._retried.add(event_id)
            retried += 1
            if self.match(event_id, str(key)).status != "no_face":
                recovered += 1
        return retried, recovered

    def merge_similar(self) -> int:
        """Fold unnamed auto identities into the identity they most resemble.

        Two identities are compared by the cosine similarity of their mean
        embeddings, which steadies as sightings add exemplars; a new face is
        only ever compared with single exemplars, so one person can end up
        under two identities that this brings back together. The closest
        pair at or above ``merge_threshold`` is merged, then the next, until
        none is left. At least one of a pair must be an unnamed auto
        identity: two people an operator named or enrolled are never merged
        here. The survivor is chosen as on the identities page.

        Returns:
            Number of identities folded into another.
        """
        merged = 0
        with self._sessions() as session:
            vectors: dict[uuid.UUID, list[NDArray[np.float32]]] = {}
            for identity_id, vector in session.execute(
                select(Embedding.identity_id, Embedding.vector).where(
                    Embedding.model_version == self._embedder.model_version
                )
            ):
                vectors.setdefault(identity_id, []).append(np.asarray(vector, dtype=np.float32))
            if len(vectors) < 2:
                return 0
            identities = {
                i.id: i for i in session.scalars(select(Identity).where(Identity.id.in_(vectors)))
            }
            sightings: dict[uuid.UUID | None, int] = {
                identity_id: int(count)
                for identity_id, count in session.execute(
                    select(FaceMatch.identity_id, func.count())
                    .where(FaceMatch.identity_id.in_(vectors))
                    .group_by(FaceMatch.identity_id)
                )
            }
            while (pair := self._closest_pair(vectors, identities)) is not None:
                first, second, similarity = pair
                keep = queries.merge_survivor([identities[first], identities[second]], sightings)
                gone = second if keep.id == first else first
                moved = queries.merge_identities(session, gone, keep.id)
                session.commit()
                vectors[keep.id] += vectors.pop(gone)
                sightings[keep.id] = sightings.get(keep.id, 0) + sightings.pop(gone, 0)
                del identities[gone]
                merged += 1
                log.info(
                    "identities merged",
                    extra={
                        "identity_id": str(keep.id),
                        "merged_id": str(gone),
                        "similarity": round(similarity, 3),
                        "sightings_moved": moved,
                    },
                )
        return merged

    def _closest_pair(
        self,
        vectors: dict[uuid.UUID, list[NDArray[np.float32]]],
        identities: dict[uuid.UUID, Identity],
    ) -> tuple[uuid.UUID, uuid.UUID, float] | None:
        """The most similar pair that may be merged, if it clears the threshold."""
        ids = [i for i in vectors if i in identities]
        if len(ids) < 2:
            return None
        means = np.stack([np.mean(vectors[i], axis=0) for i in ids])
        means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-9)
        similarity = means @ means.T
        foldable = np.array([identities[i].kind == "auto" and not identities[i].name for i in ids])
        similarity[~(foldable[:, None] | foldable[None, :])] = -1.0
        np.fill_diagonal(similarity, -1.0)
        row, column = divmod(int(np.argmax(similarity)), len(ids))
        best = float(similarity[row, column])
        if best < self.merge_threshold:
            return None
        return ids[row], ids[column], best

    def _nearest(
        self, session: Session, vector: NDArray[np.float32]
    ) -> tuple[Identity, float] | None:
        distance = Embedding.vector.cosine_distance(vector.tolist())
        row = session.execute(
            select(Embedding.identity_id, distance.label("d")).order_by(distance).limit(1)
        ).first()
        if row is None:
            return None
        identity = session.get(Identity, row[0])
        if identity is None:
            return None
        return identity, float(1.0 - row[1])

    def _refresh(
        self,
        identity: Identity,
        vector: NDArray[np.float32],
        key: str,
        now: datetime,
        similarity: float,
    ) -> None:
        """Extend an auto identity's life and keep a few sighting exemplars."""
        if identity.kind == "auto" and identity.expires_at is not None:
            identity.expires_at = now + self.unknown_retention
            for emb in identity.embeddings:
                if emb.expires_at is not None:
                    emb.expires_at = identity.expires_at
        sighting_exemplars = [e for e in identity.embeddings if e.source == "event"]
        if len(sighting_exemplars) < MAX_EXEMPLARS and similarity < 0.85:
            identity.embeddings.append(
                Embedding(
                    vector=vector.tolist(),
                    source="event",
                    source_key=key,
                    model_version=self._embedder.model_version,
                    expires_at=identity.expires_at,
                )
            )


def _rounded(age: float | None) -> float | None:
    """An estimated age as stored, to a tenth of a year."""
    return None if age is None else round(age, 1)


def purge_expired_identities(sessions: sessionmaker[Session], now: datetime | None = None) -> int:
    """Delete auto identities whose retention ran out; their matches become unlinked.

    A person on a face hot list (``Identity.hotlist``) is left alone while they
    are on it: the list is there to catch them the next time they are seen,
    however long that takes. Their date keeps counting from the last sighting,
    so taking them off the list puts them back under the rule for everyone else.
    """
    cutoff = now or datetime.now(tz=UTC)
    with sessions() as session:
        expired = list(
            session.scalars(
                select(Identity).where(Identity.expires_at <= cutoff, Identity.hotlist == "")
            )
        )
        for identity in expired:
            for match in session.scalars(
                select(FaceMatch).where(FaceMatch.identity_id == identity.id)
            ):
                match.identity_id = None
                match.status = "expired"
            session.delete(identity)
        session.commit()
    if expired:
        log.info("expired auto identities removed", extra={"count": len(expired)})
    return len(expired)


def recheck_police(sessions: sessionmaker[Session]) -> int:
    """Hold stored police sightings to the lights limits and the words now.

    Returns the number of sightings changed; see ``api.police_recheck``.
    """
    try:
        with sessions() as session:
            removed = police_recheck.recheck(session)
            removed += police_recheck.recheck_words(session)
            session.commit()
    except Exception:  # pylint: disable=broad-exception-caught
        # Housekeeping must not stop the queue; the next hour tries again.
        log.exception("police recheck failed")
        return 0
    return removed


def run(settings: Settings, jobs: FaceJobs, *, once: bool = False) -> int:
    """Poll the face queue and handle jobs until interrupted.

    Between batches, expired auto identities are purged hourly, stored police
    sightings are rechecked against the lights limits and the words hourly, and
    ``jobs.consolidate`` runs every ``settings.face_merge_interval_s``.

    Args:
        settings: Queue name and endpoint.
        jobs: Handlers.
        once: Handle at most one batch, for tests and smoke runs.

    Returns:
        Number of jobs handled.
    """
    sqs: Any = boto3.client("sqs", endpoint_url=settings.aws_endpoint_url)
    url = sqs.get_queue_url(QueueName=settings.face_queue)["QueueUrl"]
    handled = 0
    last_purge = 0.0
    last_consolidate = 0.0
    while True:
        response = sqs.receive_message(QueueUrl=url, MaxNumberOfMessages=5, WaitTimeSeconds=10)
        for message in response.get("Messages", []):
            try:
                jobs.handle(json.loads(message["Body"]))
            except RetryLater:
                # Becomes visible again after the queue's visibility timeout.
                continue
            except Exception:  # pylint: disable=broad-exception-caught
                # Leave the message for redelivery; the dead-letter queue catches repeat failures.
                log.exception("job failed")
                continue
            sqs.delete_message(QueueUrl=url, ReceiptHandle=message["ReceiptHandle"])
            handled += 1
        if time.monotonic() - last_purge > 3600:
            purge_expired_identities(jobs._sessions)  # pylint: disable=protected-access
            recheck_police(jobs._sessions)  # pylint: disable=protected-access
            last_purge = time.monotonic()
        interval = settings.face_merge_interval_s
        if 0 < interval < time.monotonic() - last_consolidate:
            try:
                jobs.consolidate()
            except Exception:  # pylint: disable=broad-exception-caught
                # Housekeeping must not stop the queue; the next pass tries again.
                log.exception("face consolidation failed")
            last_consolidate = time.monotonic()
        if once:
            return handled


def main() -> int:
    """Entry point: build the real embedder and poll forever."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    settings = Settings.from_env()
    sessions = make_session_factory(make_engine(settings.database_url))
    storage = Storage(settings.s3_bucket, endpoint_url=settings.s3_endpoint_url)
    embedder = FaceEmbedder(InsightFaceBackend(with_embedding=True))
    jobs = FaceJobs(
        sessions,
        storage,
        embedder,
        threshold=settings.face_threshold,
        unknown_retention_days=settings.unknown_retention_days,
        merge_threshold=settings.face_merge_threshold,
    )
    log.info(
        "face worker ready",
        extra={
            "queue": settings.face_queue,
            "threshold": settings.face_threshold,
            "merge_threshold": settings.face_merge_threshold,
            "merge_interval_s": settings.face_merge_interval_s,
        },
    )
    run(settings, jobs)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
