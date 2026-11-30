"""Add-on preferences."""

from bpy.types import AddonPreferences

from ..backends import _gemmi_install_hint, _gemmi_status


class CGN_AddonPreferences(AddonPreferences):
    bl_idname = __package__.rpartition(".")[0]

    def draw(self, context):
        layout = self.layout
        version, error = _gemmi_status()
        if error:
            layout.label(
                text="gemmi is not available in Blender's Python.",
                icon="ERROR",
            )
            for section in _gemmi_install_hint().split("\n"):
                layout.label(text=section)
        else:
            layout.label(
                text=f"gemmi {version} (bundled, in-process, no external interpreter)",
                icon="CHECKMARK",
            )
