"""Pure bounded SVG/SMF tools: specifications become validated bytes, never code.

MIDI is the deliberately narrow Standard MIDI File format-0 subset: 480 PPQ,
one tempo and program, explicit channel-0 note-on/off, and end-of-track.
References checked 2026-11-06: https://midi.org/standard-midi-files and the
upstream Mido SMF/meta implementation (github.com/mido/mido).
Validators accept this tool's safe subsets, not arbitrary SVG or MIDI uploads.
"""

import hashlib
import re
import struct
import xml.etree.ElementTree as ET
from collections import Counter
from typing import Annotated, Any, Literal
from xml.sax.saxutils import escape

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_SVG_BYTES = 65536
MAX_MIDI_BYTES = 16384
MAX_ELEMENTS = 256
MAX_NOTES = 512
MAX_SECONDS = 120
MAX_POLYPHONY = 16
PPQ = 480
MAX_TICKS = 230400
SVG_NS = "http://www.w3.org/2000/svg"
COLOR = re.compile(r"#[0-9a-fA-F]{6}\Z")
INTEGER = re.compile(r"(?:0|[1-9][0-9]{0,5})\Z")


class CreativeError(ValueError):
    """Static errors never embed original input or untrusted artifact bytes."""


class CreativeDTO(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


Coordinate = Annotated[int, Field(ge=0, le=1024)]
PaletteIndex = Annotated[int, Field(ge=0, le=15)]
Color = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]


class SvgRect(CreativeDTO):
    kind: Literal["rect"]
    x: Coordinate
    y: Coordinate
    width: int = Field(ge=1, le=1024)
    height: int = Field(ge=1, le=1024)
    fill: PaletteIndex


class SvgCircle(CreativeDTO):
    kind: Literal["circle"]
    cx: Coordinate
    cy: Coordinate
    radius: int = Field(ge=1, le=512)
    fill: PaletteIndex


class SvgLine(CreativeDTO):
    kind: Literal["line"]
    x1: Coordinate
    y1: Coordinate
    x2: Coordinate
    y2: Coordinate
    stroke: PaletteIndex
    stroke_width: int = Field(default=1, ge=1, le=16)


SvgElement = Annotated[SvgRect | SvgCircle | SvgLine, Field(discriminator="kind")]


def _xml_text(value: str) -> bool:
    return all(
        char in "\t\n\r"
        or 0x20 <= ord(char) <= 0xD7FF
        or 0xE000 <= ord(char) <= 0xFFFD
        or 0x10000 <= ord(char) <= 0x10FFFF
        for char in value
    )


class SvgSpec(CreativeDTO):
    width: int = Field(ge=64, le=1024)
    height: int = Field(ge=64, le=1024)
    palette: tuple[Color, ...] = Field(min_length=1, max_length=16)
    elements: tuple[SvgElement, ...] = Field(min_length=1, max_length=MAX_ELEMENTS)
    background: PaletteIndex | None = None
    title: str = Field(default="", max_length=120)

    @model_validator(mode="after")
    def bounded_geometry(self) -> "SvgSpec":
        if not _xml_text(self.title):
            raise CreativeError("SVG title contains invalid XML characters")
        if self.background is not None and self.background >= len(self.palette):
            raise CreativeError("SVG palette index is unavailable")
        for element in self.elements:
            if isinstance(element, SvgRect):
                outside = (
                    element.x + element.width > self.width
                    or element.y + element.height > self.height
                )
                color = element.fill
            elif isinstance(element, SvgCircle):
                outside = (
                    element.cx - element.radius < 0
                    or element.cy - element.radius < 0
                    or element.cx + element.radius > self.width
                    or element.cy + element.radius > self.height
                )
                color = element.fill
            else:
                outside = (
                    max(element.x1, element.x2) > self.width
                    or max(element.y1, element.y2) > self.height
                )
                color = element.stroke
            if outside or color >= len(self.palette):
                raise CreativeError("SVG geometry or palette exceeds the configured canvas")
        return self


def _tempo(tempo_bpm: int) -> int:
    return (60_000_000 + tempo_bpm // 2) // tempo_bpm


class MidiNote(CreativeDTO):
    pitch: int = Field(ge=0, le=127)
    velocity: int = Field(ge=1, le=127)
    start_tick: int = Field(ge=0, le=MAX_TICKS)
    duration_tick: int = Field(ge=1, le=MAX_TICKS)


class MidiSpec(CreativeDTO):
    tempo_bpm: int = Field(ge=30, le=240)
    program: int = Field(default=0, ge=0, le=127)
    notes: tuple[MidiNote, ...] = Field(min_length=1, max_length=MAX_NOTES)

    @model_validator(mode="after")
    def bounded_timeline(self) -> "MidiSpec":
        active: dict[int, int] = {}
        changes: list[tuple[int, int, int]] = []
        for note in self.notes:
            end = note.start_tick + note.duration_tick
            if end > MAX_TICKS or end * _tempo(self.tempo_bpm) > MAX_SECONDS * 1_000_000 * PPQ:
                raise CreativeError("MIDI exceeds the maximum duration")
            changes.extend(((note.start_tick, 1, note.pitch), (end, 0, note.pitch)))
        for tick, on, pitch in sorted(changes):
            if on:
                if pitch in active or len(active) >= MAX_POLYPHONY:
                    raise CreativeError(
                        "MIDI notes overlap on one pitch or exceed the polyphony limit"
                    )
                active[pitch] = tick
            else:
                active.pop(pitch)
        return self


def _size(data: bytes, limit: int) -> None:
    if not isinstance(data, bytes):
        raise TypeError("Creative artifact must contain bytes")
    if not data or len(data) > limit:
        raise CreativeError("Creative artifact is empty or exceeds its size limit")


def _svg_number(value: str | None, minimum: int = 0, maximum: int = 1024) -> int:
    if value is None or not INTEGER.fullmatch(value) or not minimum <= int(value) <= maximum:
        raise CreativeError("SVG contains an invalid bounded integer")
    return int(value)


def validate_svg(data: bytes) -> dict[str, Any]:
    """Parse and validate only inert generated geometry; no links, CSS, fonts or DTD."""
    _size(data, MAX_SVG_BYTES)
    if b"<!" in data or b"<?" in data:
        raise CreativeError("SVG declarations, processing instructions and entities are forbidden")
    try:
        root = ET.fromstring(data.decode("utf-8"))
    except (ET.ParseError, UnicodeError):
        raise CreativeError("SVG is not valid UTF-8 XML") from None
    if root.tag != f"{{{SVG_NS}}}svg" or set(root.attrib) != {"width", "height", "viewBox"}:
        raise CreativeError("SVG root or attributes are outside the safe subset")
    width = _svg_number(root.get("width"), 64)
    height = _svg_number(root.get("height"), 64)
    if root.get("viewBox") != f"0 0 {width} {height}" or (root.text or "").strip():
        raise CreativeError("SVG viewBox or root text is invalid")
    colors = set()
    counts: Counter[str] = Counter()
    for element in root:
        tag = element.tag.removeprefix(f"{{{SVG_NS}}}")
        if len(element) or (element.tail or "").strip():
            raise CreativeError("SVG nested content is forbidden")
        if tag == "title":
            text = element.text or ""
            if element.attrib or counts["title"] or len(text) > 120 or not _xml_text(text):
                raise CreativeError("SVG title is invalid")
        else:
            required = {
                "rect": {"x", "y", "width", "height", "fill"},
                "circle": {"cx", "cy", "r", "fill"},
                "line": {"x1", "y1", "x2", "y2", "stroke", "stroke-width"},
            }.get(tag)
            if required is None or set(element.attrib) != required or (element.text or "").strip():
                raise CreativeError("SVG element or attributes are outside the safe subset")
            color = element.get("stroke" if tag == "line" else "fill", "")
            if not COLOR.fullmatch(color):
                raise CreativeError("SVG colors must be literal hexadecimal RGB values")
            colors.add(color.casefold())
            if tag == "rect":
                x, y = _svg_number(element.get("x")), _svg_number(element.get("y"))
                w, h = _svg_number(element.get("width"), 1), _svg_number(element.get("height"), 1)
                outside = x + w > width or y + h > height
            elif tag == "circle":
                x, y = _svg_number(element.get("cx")), _svg_number(element.get("cy"))
                radius = _svg_number(element.get("r"), 1, 512)
                outside = (
                    x - radius < 0 or y - radius < 0 or x + radius > width or y + radius > height
                )
            else:
                x1, y1 = _svg_number(element.get("x1")), _svg_number(element.get("y1"))
                x2, y2 = _svg_number(element.get("x2")), _svg_number(element.get("y2"))
                _svg_number(element.get("stroke-width"), 1, 16)
                outside = max(x1, x2) > width or max(y1, y2) > height
            if outside:
                raise CreativeError("SVG geometry exceeds its canvas")
        counts[tag] += 1
    count = counts["rect"] + counts["circle"] + counts["line"]
    if not 1 <= count <= MAX_ELEMENTS + 1 or len(colors) > 16:
        raise CreativeError("SVG exceeds its geometry or palette limit")
    return {
        "width": width,
        "height": height,
        "element_count": count,
        "unique_colors": len(colors),
        "rectangles": counts["rect"],
        "circles": counts["circle"],
        "lines": counts["line"],
    }


def _vlq(value: int) -> bytes:
    result = [value & 0x7F]
    value >>= 7
    while value:
        result.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(result))


def _read_vlq(data: bytes, offset: int) -> tuple[int, int]:
    value, start = 0, offset
    for _ in range(4):
        if offset >= len(data):
            raise CreativeError("MIDI delta time is truncated")
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            if data[start:offset] != _vlq(value):
                raise CreativeError("MIDI delta time is not canonical")
            return value, offset
    raise CreativeError("MIDI delta time exceeds the standard four-byte limit")


def validate_midi(data: bytes) -> dict[str, Any]:
    """Validate a bounded format-0 file, including balanced note lifetimes."""
    _size(data, MAX_MIDI_BYTES)
    if (
        len(data) < 34
        or data[:14] != b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0"
        or data[14:18] != b"MTrk"
    ):
        raise CreativeError("MIDI requires one format-0 track with 480 PPQ")
    if int.from_bytes(data[18:22], "big") != len(data) - 22:
        raise CreativeError("MIDI track length does not match its bytes")
    track = data[22:]
    if track[:4] != b"\x00\xff\x51\x03" or track[7:9] != b"\x00\xc0" or len(track) < 10:
        raise CreativeError("MIDI must begin with one tempo and program")
    tempo, program = int.from_bytes(track[4:7], "big"), track[9]
    if not 250000 <= tempo <= 2000000 or program > 127:
        raise CreativeError("MIDI tempo or program exceeds its profile")
    offset, tick, notes, polyphony = 10, 0, 0, 0
    active: dict[int, int] = {}
    ended = False
    while offset < len(track):
        delta, offset = _read_vlq(track, offset)
        tick += delta
        if tick > MAX_TICKS or tick * tempo > MAX_SECONDS * 1_000_000 * PPQ:
            raise CreativeError("MIDI exceeds the maximum duration")
        if offset + 3 > len(track):
            raise CreativeError("MIDI message is truncated")
        status, pitch, velocity = track[offset : offset + 3]
        offset += 3
        if status == 0xFF:
            if (pitch, velocity) != (0x2F, 0) or active or offset != len(track):
                raise CreativeError("MIDI end-of-track is invalid or notes remain active")
            ended = True
            break
        if status not in {0x80, 0x90} or pitch > 127 or velocity > 127:
            raise CreativeError("MIDI message is outside the safe note-only subset")
        if status == 0x90:
            if velocity == 0 or pitch in active or len(active) >= MAX_POLYPHONY:
                raise CreativeError("MIDI note overlap, velocity or polyphony is invalid")
            active[pitch] = tick
            notes += 1
            polyphony = max(polyphony, len(active))
            if notes > MAX_NOTES:
                raise CreativeError("MIDI exceeds the maximum number of notes")
        else:
            if velocity != 0 or pitch not in active or tick <= active[pitch]:
                raise CreativeError("MIDI note-off has no positive-duration matching note")
            del active[pitch]
    if not ended or not notes:
        raise CreativeError("MIDI requires notes and a final end-of-track")
    return {
        "format": 0,
        "tracks": 1,
        "ticks_per_beat": PPQ,
        "tempo_microseconds": tempo,
        "tempo_bpm": round(60_000_000 / tempo, 6),
        "program": program,
        "note_count": notes,
        "duration_ticks": tick,
        "duration_seconds": round(tick * tempo / (PPQ * 1_000_000), 6),
        "max_polyphony": polyphony,
    }


class ToolResult(CreativeDTO):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, ser_json_bytes="base64", val_json_bytes="base64"
    )
    kind: Literal["svg", "midi"]
    mime: Literal["image/svg+xml", "audio/midi"]
    extension: Literal[".svg", ".mid"]
    data: bytes = Field(min_length=1, max_length=MAX_SVG_BYTES)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    metadata: dict[str, int | float]

    @model_validator(mode="after")
    def actual_validated_bytes(self) -> "ToolResult":
        expected_mime, expected_extension = (
            ("image/svg+xml", ".svg") if self.kind == "svg" else ("audio/midi", ".mid")
        )
        if (
            self.mime != expected_mime
            or self.extension != expected_extension
            or hashlib.sha256(self.data).hexdigest() != self.sha256
        ):
            raise CreativeError("Creative result type or checksum does not match its bytes")
        metadata = validate_svg(self.data) if self.kind == "svg" else validate_midi(self.data)
        if self.metadata != metadata:
            raise CreativeError("Creative result metadata does not match the validated artifact")
        return self


def render_svg(spec: SvgSpec) -> ToolResult:
    # Revalidate even a mutated/model_construct'ed DTO before serialization.
    spec = SvgSpec.model_validate_json(spec.model_dump_json())
    parts = [
        f'<svg xmlns="{SVG_NS}" width="{spec.width}" height="{spec.height}" viewBox="0 0 {spec.width} {spec.height}">'
    ]
    if spec.title:
        parts.append(f"<title>{escape(spec.title)}</title>")
    if spec.background is not None:
        parts.append(
            f'<rect x="0" y="0" width="{spec.width}" height="{spec.height}" fill="{spec.palette[spec.background]}"/>'
        )
    for element in spec.elements:
        if isinstance(element, SvgRect):
            parts.append(
                f'<rect x="{element.x}" y="{element.y}" width="{element.width}" height="{element.height}" fill="{spec.palette[element.fill]}"/>'
            )
        elif isinstance(element, SvgCircle):
            parts.append(
                f'<circle cx="{element.cx}" cy="{element.cy}" r="{element.radius}" fill="{spec.palette[element.fill]}"/>'
            )
        else:
            parts.append(
                f'<line x1="{element.x1}" y1="{element.y1}" x2="{element.x2}" y2="{element.y2}" stroke="{spec.palette[element.stroke]}" stroke-width="{element.stroke_width}"/>'
            )
    data = ("".join(parts) + "</svg>").encode("utf-8")
    return ToolResult(
        kind="svg",
        mime="image/svg+xml",
        extension=".svg",
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        metadata=validate_svg(data),
    )


def render_midi(spec: MidiSpec) -> ToolResult:
    spec = MidiSpec.model_validate_json(spec.model_dump_json())
    track = bytearray(
        b"\x00\xff\x51\x03"
        + _tempo(spec.tempo_bpm).to_bytes(3, "big")
        + bytes((0, 0xC0, spec.program))
    )
    events: list[tuple[int, int, int, int]] = []
    for note in spec.notes:
        events.extend(
            (
                (note.start_tick, 1, note.pitch, note.velocity),
                (note.start_tick + note.duration_tick, 0, note.pitch, 0),
            )
        )
    previous = 0
    for tick, on, pitch, velocity in sorted(events):
        track.extend(_vlq(tick - previous))
        track.extend((0x90 if on else 0x80, pitch, velocity))
        previous = tick
    track.extend(b"\x00\xff\x2f\x00")
    data = (
        b"MThd"
        + struct.pack(">IHHH", 6, 0, 1, PPQ)
        + b"MTrk"
        + struct.pack(">I", len(track))
        + track
    )
    return ToolResult(
        kind="midi",
        mime="audio/midi",
        extension=".mid",
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        metadata=validate_midi(data),
    )
