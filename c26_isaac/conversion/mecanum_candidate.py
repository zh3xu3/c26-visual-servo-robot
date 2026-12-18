"""Explicit, uncalibrated simulation candidate with independent angled rollers."""

import math


_WHEELS = (
    ("fl", 1, 0.2, 0.155),
    ("fr", -1, 0.2, -0.155),
    ("rl", -1, -0.2, 0.155),
    ("rr", 1, -0.2, -0.155),
)
_CENTER_RADIUS = 0.034
_ROLLER_RADIUS = 0.006
_ROLLER_LENGTH = 0.011


def _finite_positive(name, value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def roller_layout(radius, width, count, handedness):
    """Return roller centers and 45-degree axles in a wheel-local frame."""
    _finite_positive("radius", radius)
    _finite_positive("width", width)
    if isinstance(count, bool) or not isinstance(count, int) or count < 4:
        raise ValueError("count must be an integer >= 4")
    if handedness not in (-1, 1) or isinstance(handedness, bool):
        raise ValueError("handedness must be -1 or 1")
    centers_radius = radius - _ROLLER_RADIUS
    if centers_radius <= 0 or _ROLLER_LENGTH > width:
        raise ValueError("roller dimensions do not fit the wheel")
    rows = []
    for index in range(count):
        theta = 2.0 * math.pi * index / count
        sine, cosine = math.sin(theta), math.cos(theta)
        rows.append({
            "center": (sine * centers_radius, 0.0, cosine * centers_radius),
            "axis": (cosine / math.sqrt(2.0), handedness / math.sqrt(2.0),
                     -sine / math.sqrt(2.0)),
            "radius": _ROLLER_RADIUS,
            "length": _ROLLER_LENGTH,
            "angle_degrees": 45.0,
        })
    return rows


def body_to_wheels(vx, vy, wz, radius, half_length, half_track):
    """Map body twist to wheel angular rates in fl, fr, rl, rr order."""
    for name, value in (("vx", vx), ("vy", vy), ("wz", wz)):
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    for name, value in (("radius", radius), ("half_length", half_length),
                        ("half_track", half_track)):
        _finite_positive(name, value)
    return [(-vx + side * vy + wz * (y + side * x)) / radius
            for _, side, x, y in _WHEELS]


def author_transport_hold(stage, root="/World/C26"):
    """Explicit finite simulation transport hold; not servo calibration."""
    from pxr import Usd, UsdPhysics

    specs={f"arm_joint_{i}_joint":(UsdPhysics.RevoluteJoint,"angular",50.,2.,1.)
           for i in range(1,7)}
    specs.update({f"gripper_{side}_joint":(UsdPhysics.PrismaticJoint,"linear",1000.,10.,2.)
                  for side in ("left","right")})
    joints=[p for p in Usd.PrimRange(stage.GetPrimAtPath(root))
            if p.GetName() in specs]
    if len(joints)!=8 or {p.GetName() for p in joints}!=set(specs):
        raise ValueError("six arm and two gripper joints required")
    for prim in joints:
        schema,instance,_,_,_=specs[prim.GetName()]
        if not prim.IsA(schema):
            raise ValueError("unexpected transport joint type")
        joint=schema(prim)
        low,high=joint.GetLowerLimitAttr().Get(),joint.GetUpperLimitAttr().Get()
        if (prim.HasAPI(UsdPhysics.DriveAPI,instance) or math.isnan(low)
                or math.isnan(high) or not low<=0.<=high):
            raise ValueError("existing actuator or zero pose outside joint limits")
    for prim in joints:
        _,instance,kp,kd,limit=specs[prim.GetName()]
        drive=UsdPhysics.DriveAPI.Apply(prim,instance)
        drive.CreateTypeAttr().Set("force")
        # USD angular gain uses degrees; runtime articulation gain uses radians.
        factor=math.pi/180. if instance=="angular" else 1.
        drive.CreateStiffnessAttr().Set(kp*factor)
        drive.CreateDampingAttr().Set(kd*factor)
        drive.CreateMaxForceAttr().Set(limit)
        drive.CreateTargetPositionAttr().Set(0.)
        drive.CreateTargetVelocityAttr().Set(0.)
    return {"engineering_not_calibrated":True,"hardware_verified":False,
            "target_degrees":0.,"kp_nm_per_rad":50.,"kd_nm_per_radps":2.,
            "max_torque_nm":1.,"gripper_target_m":0.,"gripper_max_force_n":2.,
            "joints":[str(p.GetPath()) for p in joints],
            "arm_joints":[str(p.GetPath()) for p in joints if p.GetName().startswith("arm_")],
            "gripper_joints":[str(p.GetPath()) for p in joints if p.GetName().startswith("gripper_")]}


def wheel_damping_units(damping_si=None):
    """Return (USD torque/(degree/s), runtime torque/(radian/s))."""
    if damping_si is None:
        return 20.,20.*180./math.pi
    if isinstance(damping_si,bool):
        raise ValueError("wheel damping SI must be finite and positive")
    _finite_positive("wheel damping SI",damping_si)
    return damping_si*math.pi/180.,float(damping_si)


def author_candidate(stage, root="/World/C26", *, roller_mass_kg=0.001,
                     wheel_drive_damping_si=None):
    """Author separate simulation roller bodies; never saves or commands stage."""
    if isinstance(roller_mass_kg, bool):
        raise ValueError("roller_mass_kg must be finite and positive")
    _finite_positive("roller_mass_kg", roller_mass_kg)
    damping_usd,damping_runtime=wheel_damping_units(wheel_drive_damping_si)
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    root = root.rstrip("/")
    cache = UsdGeom.XformCache()
    manifest = {
        "root": root,
        "engineering_not_calibrated": True,
        "hardware_verified": False,
        "assumptions": {
            "wheel_radius_m": 0.04, "wheel_width_m": 0.035,
            "roller_count": 10, "roller_radius_m": _ROLLER_RADIUS,
            "roller_center_radius_m": _CENTER_RADIUS,
            "roller_length_m": _ROLLER_LENGTH,
            "roller_mass_kg": roller_mass_kg,
            "wheel_centers_m": {name: [x, y] for name, _, x, y in _WHEELS},
            "roller_friction_static": 1.0, "roller_friction_dynamic": 1.0,
            "roller_restitution": 0.0,
            "wheel_drive_damping": damping_usd, "wheel_drive_stiffness": 0.0,
            "wheel_drive_damping_si_requested": wheel_drive_damping_si,
            "wheel_drive_damping_si_expected": damping_runtime,
            "wheel_drive_damping_usd": damping_usd,
            "wheel_drive_max_force": 0.5,
        },
        "wheels": [], "rollers": [], "joints": [], "materials": [],
        "collision_approximation": {
            "reason": "conservative chassis envelope overlaps wheel-mounted rollers",
            "filtered_body_pairs": 0,
            "ground_and_other_self_contacts_preserved": True,
        },
    }
    material_path = f"{root}/MecanumCandidate/RollerFriction"
    material = UsdShade.Material.Define(stage, material_path)
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr().Set(1.0)
    physics_material.CreateDynamicFrictionAttr().Set(1.0)
    physics_material.CreateRestitutionAttr().Set(0.0)
    manifest["materials"].append(material_path)

    for wheel_name, handedness, _, _ in _WHEELS:
        wheel_path = f"{root}/wheel_{wheel_name}_link"
        wheel_prim = stage.GetPrimAtPath(wheel_path)
        if not wheel_prim or not wheel_prim.IsValid():
            raise ValueError(f"missing wheel prim: {wheel_path}")
        visual_path = f"{wheel_path}/Visual"
        visual = UsdGeom.Cylinder.Get(stage, visual_path)
        if not visual or not visual.GetPrim().IsValid():
            raise ValueError(f"missing wheel cylinder visual: {visual_path}")
        visual.GetAxisAttr().Set(UsdGeom.Tokens.y)
        manifest["wheels"].append({"path": wheel_path, "visual": visual_path,
                                    "visual_axis": "Y", "collision_disabled": []})
        for prim in Usd.PrimRange(wheel_prim):
            if prim.GetPath() == wheel_prim.GetPath():
                continue
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                collision = UsdPhysics.CollisionAPI(prim)
                collision.GetCollisionEnabledAttr().Set(False)
                manifest["wheels"][-1]["collision_disabled"].append(str(prim.GetPath()))

        joints = [prim for prim in Usd.PrimRange(stage.GetPrimAtPath(root))
                  if prim.IsA(UsdPhysics.RevoluteJoint)
                  and prim.GetName() == f"wheel_{wheel_name}_joint"]
        if len(joints) != 1:
            raise ValueError(f"missing or ambiguous wheel joint: {wheel_name}")
        drive = UsdPhysics.DriveAPI.Apply(joints[0], "angular")
        manifest["wheels"][-1]["drive_joint"] = str(joints[0].GetPath())
        drive.CreateTypeAttr().Set("force")
        drive.CreateStiffnessAttr().Set(0.0)
        drive.CreateDampingAttr().Set(damping_usd)
        drive.CreateMaxForceAttr().Set(0.5)
        roller_xform = cache.GetLocalToWorldTransform(wheel_prim)
        layout = roller_layout(0.04, 0.035, 10, handedness)
        for index, row in enumerate(layout):
            roller_path = f"{root}/MecanumCandidate/{wheel_name}_Roller_{index:02d}"
            roller_xform_prim = UsdGeom.Xform.Define(stage, roller_path)
            center = roller_xform.Transform(Gf.Vec3d(*row["center"]))
            axis = roller_xform.TransformDir(Gf.Vec3d(*row["axis"])).GetNormalized()
            orient = Gf.Rotation(Gf.Vec3d(0, 0, 1), axis).GetQuat()
            xformable = UsdGeom.Xformable(roller_xform_prim)
            xformable.AddTranslateOp().Set(center)
            xformable.AddOrientOp().Set(Gf.Quatf(orient))
            roller_prim = roller_xform_prim.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(roller_prim)
            # The source chassis box includes the wheel space. Filter only this
            # simplified envelope pair; rollers still collide with the world.
            base_prim = stage.GetPrimAtPath(f"{root}/base_link")
            UsdPhysics.FilteredPairsAPI.Apply(base_prim).CreateFilteredPairsRel().AddTarget(roller_path)
            manifest["collision_approximation"]["filtered_body_pairs"] += 1
            mass = UsdPhysics.MassAPI.Apply(roller_prim)
            mass.GetMassAttr().Set(roller_mass_kg)
            cylinder = UsdGeom.Cylinder.Define(stage, f"{roller_path}/Cylinder")
            cylinder.GetRadiusAttr().Set(_ROLLER_RADIUS)
            cylinder.GetHeightAttr().Set(_ROLLER_LENGTH)
            cylinder.GetAxisAttr().Set(UsdGeom.Tokens.z)
            UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(cylinder.GetPrim()).Bind(material)

            joint_path = f"{root}/MecanumCandidate/Joints/{wheel_name}_Roller_{index:02d}"
            joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
            joint.GetBody0Rel().SetTargets([wheel_path])
            joint.GetBody1Rel().SetTargets([roller_path])
            joint.GetAxisAttr().Set(UsdGeom.Tokens.z)
            local_axis = Gf.Vec3f(*row["axis"])
            local_rot0 = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*row["axis"])).GetQuat()
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(*row["center"]))
            joint.GetLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
            joint.GetLocalRot0Attr().Set(Gf.Quatf(local_rot0))
            joint.GetLocalRot1Attr().Set(Gf.Quatf(1.0))
            joint.GetCollisionEnabledAttr().Set(False)
            manifest["rollers"].append({"path": roller_path, "wheel": wheel_path,
                                        "center_local_m": list(row["center"]),
                                        "axis_local": list(row["axis"]),
                                        "radius_m": _ROLLER_RADIUS,
                                        "length_m": _ROLLER_LENGTH,
                                        "material": material_path,
                                        "freely_rotating": True})
            manifest["joints"].append({"path": joint_path, "body0": wheel_path,
                                       "body1": roller_path, "axis": "Z",
                                       "local_axis": list(local_axis),
                                       "collision_enabled": False})
    return manifest
