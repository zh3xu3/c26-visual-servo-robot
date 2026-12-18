"""Session-only isolation of unused duplicate physics scenes."""


def _path(prim):
    return str(prim.GetPath())


def isolate_physics_scene(prims, primary_path):
    """Inactivate only empty, unreferenced extra PhysicsScene prims."""
    prims = list(prims)
    primary_path = str(primary_path)
    physics_scenes = [prim for prim in prims if prim.GetTypeName() == "PhysicsScene"]
    primary = next((prim for prim in physics_scenes if _path(prim) == primary_path), None)
    if primary is None or not primary.IsActive():
        raise ValueError("primary PhysicsScene must exist and be active")

    inactive = []
    candidates = []
    for scene in physics_scenes:
        scene_path = _path(scene)
        if scene_path == primary_path or not scene.IsActive():
            continue
        if scene.GetAllChildren():
            raise ValueError(f"extra PhysicsScene has children: {scene_path}")
        prefix = scene_path.rstrip("/") + "/"
        for prim in prims:
            for relationship in prim.GetRelationships():
                for target in relationship.GetTargets():
                    target_path = str(target)
                    if target_path == scene_path or target_path.startswith(prefix):
                        raise ValueError(f"extra PhysicsScene is referenced: {scene_path}")
        candidates.append(scene)
        inactive.append(scene_path)

    for scene in candidates:
        scene.SetActive(False)
    return {
        "primary_scene": primary_path,
        "inactive_scenes": inactive,
        "scope": "session-only",
    }


def install_single_scene(raw):
    """Install session-only isolation on an environment's stage."""
    if getattr(raw, "_single_scene_installed", False):
        raise ValueError("single scene isolation already installed")
    from pxr import Usd

    primary_path = raw.world.get_physics_context().prim_path
    stage = raw.world.stage
    prims = Usd.PrimRange(stage.GetPseudoRoot(), Usd.PrimAllPrimsPredicate)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stats = isolate_physics_scene(prims, primary_path)
    raw._single_scene_stats = stats
    raw._single_scene_installed = True
    return stats
