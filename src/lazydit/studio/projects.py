"""The studio's project model: the set of open workspaces + the active one (a project is any directory)."""
import os

from lazydit import pipeline as P


class Projects:
    """The set of open workspaces + the active one. A project is ANY directory with its own out/ tree;
    code is never copied into it. The launch workspace plus every folder you open or create this
    session are remembered. Switching is in-process — no server restart."""

    def __init__(self, default_root):
        """Start with the launch workspace as the only known project and the active one."""
        self.default_root = os.path.abspath(default_root)
        self.active = self.default_root
        self.known = [self.default_root]          # session-remembered workspaces, first-seen order

    def name(self, root):
        """Display name for a workspace: its folder basename ('default' for a rootless path)."""
        return os.path.basename(os.path.abspath(root).rstrip("/")) or "default"

    def _remember(self, root):
        """Record an absolute workspace path in the known list (no duplicates); return it."""
        root = os.path.abspath(root)
        if root not in self.known:
            self.known.append(root)
        return root

    def roots(self):
        """Every workspace known this session: launch workspace first, then each opened/created folder."""
        return list(self.known)

    def list(self):
        """Known workspaces with per-project status flags (exported/planned/rendered/n_flags) for the picker."""
        items = []
        for r in self.roots():
            st = P.status(r)
            items.append({"name": self.name(r), "root": r, "active": r == self.active,
                          "is_default": r == self.default_root, "exported": st["exported"],
                          "planned": st["planned"], "rendered": st["rendered"],
                          "n_flags": st.get("n_flags")})
        return items

    def create(self, path):
        """Create a new project at an arbitrary workspace PATH (seeding out/export/); the folder must be
        empty or not yet exist, so an import never clobbers existing work."""
        root = os.path.abspath(os.path.expanduser((path or "").strip()))
        if not root or root == os.path.abspath(os.sep):
            raise ValueError("a workspace folder path is required")
        if os.path.isdir(root) and os.listdir(root):
            raise FileExistsError(f"'{root}' already exists and isn't empty")
        os.makedirs(os.path.join(root, "out", "export"), exist_ok=True)
        return self._remember(root)

    def open(self, path):
        """Open ANY existing directory as the active workspace (creating its out/export/ if missing)."""
        root = os.path.abspath(os.path.expanduser((path or "").strip()))
        if not root or not os.path.isdir(root):
            raise ValueError(f"not a folder: {path!r}")
        os.makedirs(os.path.join(root, "out", "export"), exist_ok=True)
        self.active = self._remember(root)
        return self.active
