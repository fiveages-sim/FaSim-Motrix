"""Unit tests that do not require RenderApp or FaSim assets."""

from __future__ import annotations

import math

from pathlib import Path

from fasim_motrix.camera import orbit_from_lookat, read_isaac_perspective_camera


def test_orbit_reconstructs_eye():
    pos = (1.6243476352100576, 0.590440596723587, 1.4025531004696883)
    tgt = (-0.30433641041493753, -0.2131250285245716, 0.45028509006724393)
    orbit = orbit_from_lookat(pos, tgt)
    assert orbit is not None
    lookat, distance, elevation, azimuth = orbit
    er = math.radians(elevation)
    ar = math.radians(azimuth)
    # Motrix azimuth is the opposite of the eye->target bearing.
    px = lookat[0] - distance * math.cos(er) * math.cos(ar)
    py = lookat[1] - distance * math.cos(er) * math.sin(ar)
    pz = lookat[2] - distance * math.sin(er)
    assert math.isclose(px, pos[0], abs_tol=1e-9)
    assert math.isclose(py, pos[1], abs_tol=1e-9)
    assert math.isclose(pz, pos[2], abs_tol=1e-9)


def test_read_isaac_perspective_camera_reads_root_layer_without_opening_payloads(
    tmp_path: Path, capfd
) -> None:
    usd_path = tmp_path / "scene.usda"
    usd_path.write_text(
        """#usda 1.0
(
    customLayerData = {
        dictionary cameraSettings = {
            dictionary Perspective = {
                double3 position = (1.5, 2.5, 3.5)
                double3 target = (0.0, 0.5, 1.0)
            }
        }
    }
    defaultPrim = "World"
)
def Xform "World"
{
    def "MissingProp" (
        prepend payload = @https://invalid.example/missing_asset.usd@
    )
    {
    }
}
""",
        encoding="utf-8",
    )

    cam = read_isaac_perspective_camera(usd_path)
    captured = capfd.readouterr()
    assert cam == ((1.5, 2.5, 3.5), (0.0, 0.5, 1.0))
    assert "Could not open asset" not in captured.err
