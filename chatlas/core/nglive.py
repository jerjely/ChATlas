"""A local Neuroglancer viewer that ChATlas controls and reads live (the EM itself streams from the cloud straight
into the browser, as in any Neuroglancer; this server only hands out the viewer and keeps its state)."""
import webbrowser

import numpy as np

SYN_LAYER = "synapses"
OUTLINE_LAYER = "outline"
CELL_EM_LAYER = "cell-only EM"
CAND_LAYER = "candidates"
# keys while reviewing proposed synapses (Neuroglancer key names)
# J / K as well: ] and [ need Alt Gr / Option on Hungarian and other keyboards, which Neuroglancer does not see as ] [
REVIEW_KEYS = {"keyy": "accept", "keyn": "reject", "bracketright": "skip", "bracketleft": "back",
               "keyj": "skip", "keyk": "back", "keyp": "partner"}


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
        self._actions = []
        self._cell_em = None
        for key, name in REVIEW_KEYS.items():
            self.viewer.actions.add(f"chatlas-{name}", lambda s, n=name: self._queue_action(n))
        with self.viewer.config_state.txn() as c:
            for key, name in REVIEW_KEYS.items():
                c.input_event_bindings.viewer[key] = f"chatlas-{name}"

    def _queue_action(self, name):
        with self._lock:
            self._actions.append(name)

    def take_actions(self):
        """Review keys pressed in Neuroglancer since the last call ('accept', 'reject', 'skip', 'back')."""
        with self._lock:
            out, self._actions = self._actions, []
        return out

    def _on_change(self):
        try:
            p = self.viewer.shared_state.raw_state.get("position")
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

    def add_line(self, aid, a_vox, b_vox, description=None):
        """Add a synapse line (presynaptic end first)."""
        ng = self.ng
        with self.viewer.txn() as s:
            s.layers[SYN_LAYER].annotations.append(ng.LineAnnotation(
                id=str(aid), point_a=list(map(float, a_vox)), point_b=list(map(float, b_vox)), description=description))

    def replace_line(self, aid, a_vox, b_vox):
        """Move both ends of an existing line (e.g. to another partner cell)."""
        ng = self.ng
        with self.viewer.txn() as s:
            ann = s.layers[SYN_LAYER].annotations
            for k, x in enumerate(ann):
                if str(x.id) == str(aid):
                    ann[k] = ng.LineAnnotation(id=str(aid), point_a=list(map(float, a_vox)),
                                               point_b=list(map(float, b_vox)), description=x.description)
                    return True
        return False

    def remove_line(self, aid):
        """Delete one synapse line; returns (pointA, pointB, description) or None."""
        with self.viewer.txn() as s:
            ann = s.layers[SYN_LAYER].annotations
            for k, x in enumerate(ann):
                if str(x.id) == str(aid):
                    out = (np.asarray(x.point_a, float), np.asarray(x.point_b, float), x.description)
                    del ann[k]
                    return out
        return None

    def set_line_note(self, aid, text):
        """The line's description (shown in Neuroglancer's annotation list, saved with the session)."""
        ng = self.ng
        with self.viewer.txn() as s:
            ann = s.layers[SYN_LAYER].annotations
            for k, x in enumerate(ann):
                if str(x.id) == str(aid):
                    ann[k] = ng.LineAnnotation(id=str(aid), point_a=list(x.point_a), point_b=list(x.point_b),
                                               description=text or None)
                    return True
        return False

    def set_layer_visible(self, name, visible):
        with self.viewer.txn() as s:
            if name in s.layers:
                s.layers[name].visible = bool(visible)

    def add_cell_em(self, store, dim=None):
        """Layer with the EM of the target and a band around it; everything else dimmed (or hidden)."""
        from .emcells import CELL_EM_SHADER, neuroglancer_volume
        ng = self.ng
        self._cell_em = neuroglancer_volume(store, ng)
        with self.viewer.txn() as s:
            if CELL_EM_LAYER in s.layers:
                del s.layers[CELL_EM_LAYER]
            # just above the EM: the segmentation tint and the annotations stay on top
            names = [l.name for l in s.layers]
            after = names[names.index("EM") + 1:] if "EM" in names else []
            moved = [(n, s.layers[n].layer) for n in after]
            for n in after:
                del s.layers[n]
            shader = CELL_EM_SHADER if dim is None else CELL_EM_SHADER.replace("default=0.8", f"default={dim:g}")
            s.layers[CELL_EM_LAYER] = ng.ImageLayer(source=self._cell_em, shader=shader)
            for n, layer in moved:
                s.layers[n] = layer
            s.selected_layer.layer = SYN_LAYER

    def remove_cell_em(self):
        with self.viewer.txn() as s:
            if CELL_EM_LAYER in s.layers:
                del s.layers[CELL_EM_LAYER]
        self._cell_em = None

    def set_candidates(self, items, current=None, around=None):
        """Show proposed synapses as points: items = [(position vox, kind)]; the current one is larger."""
        ng = self.ng
        with self.viewer.txn() as s:
            if CAND_LAYER not in s.layers:
                s.layers[CAND_LAYER] = ng.LocalAnnotationLayer(dimensions=s.dimensions)
                s.layers[CAND_LAYER].shader = (
                    "void main() { setColor(prop_color()); setPointMarkerSize(prop_size()); }")
                s.layers[CAND_LAYER].annotation_properties = [
                    ng.AnnotationPropertySpec(id="color", type="rgb", default="#ffcc00"),
                    ng.AnnotationPropertySpec(id="size", type="float32", default=8)]
            anns = []
            centre = current if current is not None else around
            if centre is not None and len(items) > 60:
                # only the 60 candidates nearest the current one: every change sends the whole state to the browser
                centre = int(min(max(centre, 0), len(items) - 1))
                P = np.array([p for p, _ in items], float)
                near = np.argsort(((P - P[centre]) ** 2).sum(1))[:60]
                keep = set(int(i) for i in near) | {centre}
            else:
                keep = None
            for i, (p, kind) in enumerate(items):
                if keep is not None and i not in keep:
                    continue
                col = "#ff3b6b" if kind == "input" else "#3aa0ff"
                anns.append(ng.PointAnnotation(id=f"c{i}", point=list(map(float, p)),
                                               props=[col, 22.0 if i == current else 9.0]))
            s.layers[CAND_LAYER].annotations = anns
            s.selected_layer.layer = SYN_LAYER

    def go_to(self, position_vox):
        with self.viewer.txn() as s:
            s.position = list(map(float, position_vox))
