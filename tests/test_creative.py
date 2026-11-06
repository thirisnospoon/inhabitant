import hashlib
import struct
import xml.etree.ElementTree as ET

import pytest
from pydantic import ValidationError

from app.creative import (
    MAX_ELEMENTS,
    MAX_MIDI_BYTES,
    MAX_NOTES,
    MAX_SVG_BYTES,
    SVG_NS,
    CreativeError,
    MidiNote,
    MidiSpec,
    SvgCircle,
    SvgLine,
    SvgRect,
    SvgSpec,
    ToolResult,
    render_midi,
    render_svg,
    validate_midi,
    validate_svg,
)


def svg_spec(**changes):
    return SvgSpec(
        **{
            "width": 256,
            "height": 128,
            "palette": ("#123456", "#fedcba"),
            "elements": (
                SvgRect(kind="rect", x=0, y=0, width=64, height=32, fill=0),
                SvgCircle(kind="circle", cx=128, cy=64, radius=16, fill=1),
                SvgLine(kind="line", x1=0, y1=128, x2=256, y2=0, stroke=0, stroke_width=2),
            ),
            **changes,
        }
    )


def midi_spec(**changes):
    return MidiSpec(
        **{
            "tempo_bpm": 120,
            "notes": (MidiNote(pitch=60, velocity=64, start_tick=0, duration_tick=480),),
            **changes,
        }
    )


def svg_bytes(content, **attrs):
    values = {"width": "128", "height": "128", "viewBox": "0 0 128 128", **attrs}
    attributes = " ".join(f'{key}="{value}"' for key, value in values.items())
    return f'<svg xmlns="{SVG_NS}" {attributes}>{content}</svg>'.encode()


def midi_bytes(track):
    return (
        b"MThd"
        + struct.pack(">IHHH", 6, 0, 1, 480)
        + b"MTrk"
        + struct.pack(">I", len(track))
        + track
    )


def test_svg_is_deterministic_real_geometry_with_validated_hash_and_xml_escaping():
    title = '</title><script>alert("x")</script>& прозрачный'
    result = render_svg(svg_spec(title=title, background=1))
    assert result == render_svg(svg_spec(title=title, background=1))
    assert result.kind == "svg" and result.mime == "image/svg+xml" and result.extension == ".svg"
    assert result.sha256 == hashlib.sha256(result.data).hexdigest()
    root = ET.fromstring(result.data)
    assert root.find(f"{{{SVG_NS}}}title").text == title
    assert root.find(f"{{{SVG_NS}}}script") is None
    assert result.metadata == validate_svg(result.data)
    assert result.metadata["element_count"] == 4
    assert result.metadata["rectangles"] == 2
    assert len(result.data) < MAX_SVG_BYTES
    assert ToolResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    "changes",
    [
        {"width": 63},
        {"height": 1025},
        {"width": True},
        {"palette": ("red",)},
        {"palette": ("url(https://outside.invalid/a)",)},
        {"palette": ('#ffffff" onload="bad',)},
        {"palette": tuple("#ffffff" for _ in range(17))},
        {"background": 2},
        {"title": "bad\x00title"},
        {"elements": ()},
        {"elements": (SvgRect(kind="rect", x=255, y=0, width=2, height=1, fill=0),)},
        {"elements": (SvgCircle(kind="circle", cx=0, cy=0, radius=1, fill=0),)},
        {"elements": (SvgLine(kind="line", x1=0, y1=0, x2=257, y2=0, stroke=0),)},
    ],
)
def test_svg_spec_rejects_unsafe_or_out_of_bounds_parameters(changes):
    with pytest.raises(ValidationError):
        svg_spec(**changes)


def test_svg_unknown_code_attributes_and_element_types_are_not_a_tool_language():
    for extra in ({"onload": "run()"}, {"href": "https://outside.invalid"}, {"style": "url(x)"}):
        with pytest.raises(ValidationError):
            SvgRect(kind="rect", x=0, y=0, width=1, height=1, fill=0, **extra)
    with pytest.raises(ValidationError):
        SvgSpec.model_validate_json(
            '{"width":128,"height":128,"palette":["#ffffff"],"elements":[{"kind":"path","d":"M0 0"}]}'
        )


@pytest.mark.parametrize(
    "content",
    [
        "<script>alert(1)</script>",
        "<foreignObject><body>bad</body></foreignObject>",
        '<image href="https://outside.invalid/a"/>',
        '<path d="M0 0"/>',
        '<rect x="0" y="0" width="1" height="1" fill="#ffffff" onload="alert(1)"/>',
        '<rect x="0" y="0" width="1" height="1" fill="url(https://outside.invalid)"/>',
        '<rect x="0" y="0" width="129" height="1" fill="#ffffff"/>',
        '<circle cx="0" cy="0" r="1" fill="#ffffff"/>',
        '<g><rect x="0" y="0" width="1" height="1" fill="#ffffff"/></g>',
        "<title><script>bad</script></title>",
        '<?xml-stylesheet href="https://outside.invalid/a"?>',
        "<!-- hidden instructions -->",
    ],
)
def test_svg_output_validator_rejects_active_or_unbounded_xml(content):
    with pytest.raises(CreativeError):
        validate_svg(svg_bytes(content))


def test_svg_external_entities_size_and_palette_limits_fail_without_resolution():
    data = b'<!DOCTYPE svg [<!ENTITY ext SYSTEM "file:///private">]>' + svg_bytes(
        "<title>&ext;</title>"
    )
    with pytest.raises(CreativeError, match="forbidden"):
        validate_svg(data)
    with pytest.raises(CreativeError):
        validate_svg(b"x" * (MAX_SVG_BYTES + 1))
    with pytest.raises(CreativeError):
        validate_svg(
            svg_bytes(
                '<rect x="0" y="0" width="1" height="1" fill="#ffffff"/>',
                viewBox="0 0 999999 999999",
            )
        )


def test_maximum_svg_geometry_is_bounded_and_not_a_blank_success():
    shapes = tuple(
        SvgRect(kind="rect", x=index, y=0, width=1, height=1, fill=0)
        for index in range(MAX_ELEMENTS)
    )
    result = render_svg(svg_spec(width=1024, height=1024, elements=shapes, background=1))
    assert result.metadata["element_count"] == MAX_ELEMENTS + 1
    with pytest.raises(ValidationError):
        svg_spec(width=1024, elements=shapes + shapes[:1])
    with pytest.raises(CreativeError):
        validate_svg(svg_bytes(""))


def test_one_note_matches_an_independent_standard_midi_binary_vector():
    # SMF0, one track, 480 PPQ, 500000 us/beat, program0, note60/v64,
    # duration480 encoded as VLQ 83 60, matching note-off, then EOT.
    expected = bytes.fromhex(
        "4d546864000000060000000101e0 4d54726b00000017 "
        "00ff510307a120 00c000 00903c40 8360803c00 00ff2f00"
    )
    result = render_midi(midi_spec())
    assert result.data == expected
    assert result == render_midi(midi_spec())
    assert result.mime == "audio/midi" and result.extension == ".mid"
    assert result.sha256 == hashlib.sha256(expected).hexdigest()
    assert result.metadata["duration_seconds"] == 0.5
    assert result.metadata["note_count"] == 1 and result.metadata["max_polyphony"] == 1
    assert validate_midi(expected) == result.metadata
    assert ToolResult.model_validate_json(result.model_dump_json()) == result


def test_polyphony_and_same_tick_rearticulation_are_deterministic_under_input_reordering():
    notes = (
        MidiNote(pitch=60, velocity=64, start_tick=0, duration_tick=480),
        MidiNote(pitch=64, velocity=80, start_tick=0, duration_tick=960),
        MidiNote(pitch=60, velocity=90, start_tick=480, duration_tick=480),
    )
    result = render_midi(midi_spec(notes=notes))
    assert result == render_midi(midi_spec(notes=tuple(reversed(notes))))
    assert result.metadata["max_polyphony"] == 2
    assert result.metadata["note_count"] == 3
    assert result.metadata["duration_seconds"] == 1.0


def test_midi_note_and_duration_limits_reject_ambiguous_or_resource_heavy_music():
    for changes in (
        {"pitch": 128},
        {"velocity": 0},
        {"start_tick": -1},
        {"duration_tick": 0},
        {"pitch": True},
    ):
        with pytest.raises(ValidationError):
            MidiNote(
                **{"pitch": 60, "velocity": 64, "start_tick": 0, "duration_tick": 480, **changes}
            )
    with pytest.raises(ValidationError):
        midi_spec(notes=())
    with pytest.raises(ValidationError):
        midi_spec(
            notes=(
                MidiNote(pitch=60, velocity=64, start_tick=0, duration_tick=480),
                MidiNote(pitch=60, velocity=65, start_tick=240, duration_tick=480),
            )
        )
    with pytest.raises(ValidationError):
        midi_spec(
            notes=tuple(
                MidiNote(pitch=pitch, velocity=64, start_tick=0, duration_tick=480)
                for pitch in range(17)
            )
        )
    with pytest.raises(ValidationError):
        midi_spec(
            tempo_bpm=30,
            notes=(MidiNote(pitch=60, velocity=64, start_tick=28800, duration_tick=1),),
        )
    with pytest.raises(ValidationError):
        midi_spec(tempo_bpm=29)


def test_maximum_notes_and_exact_maximum_duration_are_supported_with_finite_output():
    notes = tuple(
        MidiNote(pitch=index % 128, velocity=64, start_tick=index, duration_tick=1)
        for index in range(MAX_NOTES)
    )
    result = render_midi(midi_spec(notes=notes))
    assert result.metadata["note_count"] == MAX_NOTES
    assert len(result.data) < MAX_MIDI_BYTES
    with pytest.raises(ValidationError):
        midi_spec(notes=notes + notes[:1])
    boundary = render_midi(
        midi_spec(
            tempo_bpm=120,
            notes=(MidiNote(pitch=60, velocity=64, start_tick=0, duration_tick=115200),),
        )
    )
    assert boundary.metadata["duration_seconds"] == 120


@pytest.mark.parametrize(
    "track",
    [
        b"\x00\xff\x51\x03\x07\xa1\x20\x00\xc0\x00\x00\xff\x2f\x00",  # No notes.
        b"\x00\xff\x51\x03\x07\xa1\x20\x00\xc0\x00\x00\x90\x3c\x40\x00\xff\x2f\x00",  # Stuck note.
        b"\x00\xff\x51\x03\x07\xa1\x20\x00\xc0\x00\x00\x80\x3c\x00\x00\xff\x2f\x00",  # Unmatched off.
        b"\x00\xff\x51\x03\x07\xa1\x20\x00\xc0\x00\x80\x80\x80\x80\x00\x90\x3c\x40",  # VLQ >4 bytes.
        b"\x00\xff\x51\x03\x07\xa1\x20\x00\xc0\x00\x80\x00\x90\x3c\x40",  # Noncanonical VLQ.
        b"\x00\xff\x51\x03\x07\xa1\x20\x00\xc0\x00\x00\xf0\x00\x00",  # SysEx outside subset.
    ],
)
def test_midi_structural_validator_rejects_bad_lifetimes_or_unsupported_messages(track):
    with pytest.raises(CreativeError):
        validate_midi(midi_bytes(track))


def test_midi_chunk_lengths_header_trailing_bytes_and_truncation_are_checked():
    valid = render_midi(midi_spec()).data
    variants = [
        valid[:-1],
        valid + b"trailing",
        b"not MIDI",
        valid[:8] + b"\x00\x01" + valid[10:],
        valid[:18] + b"\xff\xff\xff\xff" + valid[22:],
        b"x" * (MAX_MIDI_BYTES + 1),
    ]
    for data in variants:
        with pytest.raises(CreativeError):
            validate_midi(data)


def test_result_requires_valid_bytes_matching_mime_hash_and_structural_metadata():
    result = render_svg(svg_spec())
    for changes in (
        {"sha256": "0" * 64},
        {"mime": "audio/midi"},
        {"extension": ".mid"},
        {"metadata": {}},
        {"metadata": {**result.metadata, "circles": True}},
    ):
        with pytest.raises(ValidationError):
            ToolResult(**{**result.model_dump(), **changes})
    text = "Я написал мелодию".encode()
    with pytest.raises(ValidationError):
        ToolResult(
            kind="midi",
            mime="audio/midi",
            extension=".mid",
            data=text,
            sha256=hashlib.sha256(text).hexdigest(),
            metadata={},
        )


def test_renderers_revalidate_untrusted_bypassed_or_mutated_dtos():
    spec = svg_spec()
    poisoned = spec.model_copy(update={"palette": ("url(file:///secret)",)})
    with pytest.raises(ValidationError):
        render_svg(poisoned)
    unsafe = midi_spec().model_copy(update={"notes": ()})
    with pytest.raises(ValidationError):
        render_midi(unsafe)
