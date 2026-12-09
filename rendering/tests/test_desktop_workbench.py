"""Interaction tests for the shared desktop shell without a rendering device."""
import importlib.util
from pathlib import Path
import unittest

try:
    import tkinter as tk
except ImportError:
    tk = None


@unittest.skipIf(tk is None, "Tk is not installed")
class DesktopWorkbenchTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.addCleanup(self.root.destroy)
        path = Path(__file__).resolve().parents[1] / "examples/_desktop_workbench.py"
        spec = importlib.util.spec_from_file_location("phymeo_test_workbench", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.changes = []
        self.root.geometry("1000x600")
        self.shell = module.build_workbench(
            self.root, title="Scene", view_names=("Overview", "Top"), scene_entries=(),
            orbit_enabled=False, select_view=self.changes.append,
            toggle_pause=lambda: None, reset_camera=None,
        )
        self.root.update()

    def test_selection_survives_reorder_and_does_not_move_camera(self):
        shell = self.shell
        shell.set_scene_entries((("Left", "left"), ("Right", "right")))
        tree = shell.scene_tree
        tree.selection_set(tree.get_children(tree.get_children()[0])[1])
        self.root.update()
        self.assertEqual(shell.selected_scene.get(), "right")
        self.assertEqual(shell.choice.get(), "0  Overview")
        self.assertEqual(self.changes, [])
        shell.set_scene_entries((("Right", "right"), ("Left", "left")))
        self.root.update()
        self.assertEqual(tree.item(tree.selection()[0], "text"), "Right")
        shell.selector.current(1)
        shell.selector.event_generate("<<ComboboxSelected>>")
        self.root.update()
        self.assertEqual(self.changes, [1])
        self.assertEqual(shell.selected_scene.get(), "right")

    def test_empty_single_and_invalid_declarations(self):
        shell = self.shell
        self.assertFalse(shell.scene_tree.winfo_viewable())
        shell.set_scene_entries((("Box", "box"),))
        self.root.update()
        self.assertTrue(shell.scene_tree.winfo_viewable())
        with self.assertRaises(ValueError):
            shell.set_scene_entries((("Box", "box"), ("Duplicate", "box")))
        tree = shell.scene_tree
        self.assertEqual(len(tree.get_children(tree.get_children()[0])), 1)
        shell.set_scene_entries(())
        self.root.update()
        self.assertFalse(tree.winfo_viewable())
        self.assertEqual(tree.get_children(), ())
