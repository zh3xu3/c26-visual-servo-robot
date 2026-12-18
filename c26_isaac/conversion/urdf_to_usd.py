#!/usr/bin/env python3
import os, sys, xml.etree.ElementTree as ET, math
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf, UsdShade

def parse_urdf(urdf_path):
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    links, joints, materials = {}, {}, {}
    for mat in root.findall("material"):
        name = mat.get("name")
        color = mat.find("color")
        if color is not None:
            materials[name] = [float(x) for x in color.get("rgba").split()]
    for link in root.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        mass = 0.001
        if inertial is not None:
            m = inertial.find("mass")
            if m is not None: mass = float(m.get("value"))
        visual = link.find("visual")
        geom = None
        if visual is not None:
            g = visual.find("geometry")
            if g is not None:
                box = g.find("box")
                cyl = g.find("cylinder")
                sph = g.find("sphere")
                if box is not None:
                    geom = ("box", [float(x) for x in box.get("size").split()])
                elif cyl is not None:
                    geom = ("cylinder", float(cyl.get("radius")), float(cyl.get("length")))
                elif sph is not None:
                    geom = ("sphere", float(sph.get("radius")))
        links[name] = {"mass": mass, "geom": geom}
    for joint in root.findall("joint"):
        name = joint.get("name")
        jtype = joint.get("type")
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        origin = joint.find("origin")
        xyz = [0, 0, 0]
        rpy = [0, 0, 0]
        if origin is not None:
            if origin.get("xyz"): xyz = [float(x) for x in origin.get("xyz").split()]
            if origin.get("rpy"): rpy = [float(x) for x in origin.get("rpy").split()]
        axis_vec = [0, 0, 1]
        ax = joint.find("axis")
        if ax is not None: axis_vec = [float(x) for x in ax.get("xyz").split()]
        limit = joint.find("limit")
        lower = upper = effort = velocity = 0
        if limit is not None:
            lower = float(limit.get("lower", 0))
            upper = float(limit.get("upper", 0))
        if axis_vec == [1, 0, 0]: axis_token = "X"
        elif axis_vec == [0, 1, 0]: axis_token = "Y"
        else: axis_token = "Z"
        joints[name] = {"type": jtype, "parent": parent, "child": child, "xyz": xyz, "rpy": rpy, "axis": axis_token, "lower": lower, "upper": upper}
    return links, joints, materials

def create_usd(urdf_path, usd_path):
    links, joints, materials = parse_urdf(urdf_path)
    stage = Usd.Stage.CreateNew(usd_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetMetadata("metersPerUnit", 1.0)
    UsdGeom.Xform.Define(stage, "/C26")
    for name, rgba in materials.items():
        mat_path = f"/C26/Materials/{name}"
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(rgba[0], rgba[1], rgba[2]))
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(rgba[3])
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for name, data in links.items():
        link_path = f"/C26/{name}"
        UsdGeom.Xform.Define(stage, link_path)
        if data["geom"]:
            gtype = data["geom"][0]
            geom_path = f"{link_path}/Visual"
            if gtype == "box":
                box = UsdGeom.Cube.Define(stage, geom_path)
                box.GetSizeAttr().Set(1.0)
                box.AddScaleOp().Set(Gf.Vec3d(data["geom"][1][0], data["geom"][1][1], data["geom"][1][2]))
            elif gtype == "cylinder":
                cyl = UsdGeom.Cylinder.Define(stage, geom_path)
                cyl.GetRadiusAttr().Set(data["geom"][1])
                cyl.GetHeightAttr().Set(data["geom"][2])
            elif gtype == "sphere":
                s = UsdGeom.Sphere.Define(stage, geom_path)
                s.GetRadiusAttr().Set(data["geom"][1])
        UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(link_path))
        mass_api = UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(link_path))
        mass_api.GetMassAttr().Set(data["mass"])
    for name, data in joints.items():
        jtype = data["type"]
        joint_path = f"/C26/Joints/{name}"
        if jtype == "fixed":
            joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
        elif jtype == "revolute":
            joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
            joint.GetLowerLimitAttr().Set(data["lower"] * 180 / math.pi)
            joint.GetUpperLimitAttr().Set(data["upper"] * 180 / math.pi)
            joint.GetAxisAttr().Set(data["axis"])
        elif jtype == "prismatic":
            joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
            joint.GetLowerLimitAttr().Set(data["lower"])
            joint.GetUpperLimitAttr().Set(data["upper"])
            joint.GetAxisAttr().Set(data["axis"])
        elif jtype == "continuous":
            joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
            joint.GetAxisAttr().Set(data["axis"])
        joint.GetBody1Rel().SetTargets([f"/C26/{data['parent']}"])
        joint.GetBody0Rel().SetTargets([f"/C26/{data['child']}"])
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0))
        joint.GetLocalPos1Attr().Set(Gf.Vec3f(*data["xyz"]))
    UsdPhysics.Scene.Define(stage, "/C26/PhysicsScene")
    stage.GetRootLayer().Save()
    print(f"USD written to {usd_path}")
    print(f"Links: {len(links)}, Joints: {len(joints)}, Materials: {len(materials)}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    urdf = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base_dir, "assets", "urdf", "c26_flat.urdf")
    usd = sys.argv[2] if len(sys.argv) > 2 else os.path.join(base_dir, "assets", "usd", "c26.usd")
    os.makedirs(os.path.dirname(usd), exist_ok=True)
    create_usd(urdf, usd)
