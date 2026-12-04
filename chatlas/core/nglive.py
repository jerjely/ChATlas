"""A local Neuroglancer viewer that ChATlas controls and reads live (the EM itself streams from the cloud straight
into the browser, as in any Neuroglancer; this server only hands out the viewer and keeps its state)."""
import webbrowser

import numpy as np

SYN_LAYER = "synapses"
OUTLINE_LAYER = "outline"


class LiveNeuroglancer:
    def __init__(self):
        import neuroglancer as ng                      # imported here: only needed for annotation sessions
        self.ng = ng
        ng.set_server_bind_address("127.0.0.1", 0)
        self.viewer = ng.Viewer()
        # every position Neuroglancer reports (scrolling fast can pass many sections between two reads)
        import threading
        self._lock = threading.Lock()
        self._positions = []
        self.viewer.shared_state.add_changed_callback(self._on_change)

    def _on_change(self):
        try:
            p = self.viewer.state.position
            if p is not None and len(p):
                with self._lock:
                    self._positions.append(np.asarray(p, float))
                    del self._positions[:-5000]
        except Exception:
            pass

    def take_positions(self):
        """All positions reported since the last call (oldest first)."""
        with self._lock:
            out, self._positions = self._positions, []
        return out

    @property
    def url(self):
        return self.viewer.get_viewer_url()

    def open_browser(self):
        webbrowser.open(self.url)

    def setup(self, img_source, seg_source, target, position_vox, vox_nm=(16, 16, 40), annotations=None,
              synapse_color="#ffcc00", cell_color="#00c864"):
        """EM + the target cell + an empty (or restored) line-annotation layer with the line tool active."""
        ng = self.ng
        dims = ng.CoordinateSpace(names=["x", "y", "z"], units="nm", scales=list(map(float, vox_nm)))
        with self.viewer.txn() as s:
            s.dimensions = dims
            if img_source:
                s.layers["EM"] = ng.ImageLayer(source=img_source)
            if seg_source:
                s.layers["cells"] = ng.SegmentationLayer(source=seg_source, segments=[int(target)])
                s.layers["cells"].selected_alpha = 0.45       # the target clearly tinted, the EM still readable
                s.layers["cells"].not_selected_alpha = 0.0
                s.layers["cells"].segment_colors = {int(target): cell_color}
            # the target's outline in the current section, drawn by ChATlas from its mesh (works without the
            # segmentation loading in the browser, and is exactly the cell ChATlas tracks)
            s.layers[OUTLINE_LAYER] = ng.LocalAnnotationLayer(dimensions=dims)
            s.layers[OUTLINE_LAYER].shader = (
                f'#uicontrol vec3 color color(default="{cell_color}")\n'
                "#uicontrol float width slider(min=0.5, max=6, default=2)\n"
                "void main() { setColor(color); setLineWidth(width); setEndpointMarkerSize(0.0); }")
            s.layers[SYN_LAYER] = ng.LocalAnnotationLayer(dimensions=dims,
                                                          linked_segmentation_layer={"segments": "cells"} if seg_source else None)
            s.layers[SYN_LAYER].annotation_color = synapse_color
            for a in annotations or []:
                s.layers[SYN_LAYER].annotations.append(ng.LineAnnotation(
                    id=str(a["id"]), point_a=list(map(float, a["pointA"])), point_b=list(map(float, a["pointB"])),
                    description=a.get("description")))
            s.layers[SYN_LAYER].tool = "annotateLine"
            s.selected_layer.layer = SYN_LAYER
            s.selected_layer.visible = True
            s.position = list(map(float, position_vox))
            s.cross_section_scale = 0.4                  # zoomed in: full-resolution EM
            s.projection_scale = 4000
            s.layout = "xy-3d"
            s.show_slices = False
            s.gpu_memory_limit = 3_000_000_000
            s.system_memory_limit = 6_000_000_000
            s.concurrent_downloads = 64

    def read(self):
        """(position in voxels, [(id, pointA, pointB)] of the synapse lines, full state dict)."""
        st = self.viewer.state
        pos = np.asarray(st.position, float) if st.position is not None and len(st.position) else None
        lines = []
        if SYN_LAYER in st.layers:
            for a in st.layers[SYN_LAYER].annotations:
                if a.type == "line":
                    lines.append((a.id, np.asarray(a.point_a, float), np.asarray(a.point_b, float)))
        return pos, lines, st

    def state_json(self):
        return self.viewer.state.to_json()

    def set_outline(self, segments_vox):
        """Replace the outline with line segments (M, 2, 3) in voxel coordinates."""
        ng = self.ng
        anns = [ng.LineAnnotation(id=f"o{i}", point_a=list(map(float, a)), point_b=list(map(float, b)))
                for i, (a, b) in enumerate(np.asarray(segments_vox, float))]
        with self.viewer.txn() as s:
            if OUTLINE_LAYER in s.layers:
                s.layers[OUTLINE_LAYER].annotations = anns

    def go_to(self, position_vox):
        with self.viewer.txn() as s:
            s.position = list(map(float, position_vox))
