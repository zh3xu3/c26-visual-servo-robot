#!/usr/bin/env python3
import os, sys
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf

def add_lidar(usd_path, output_path=None):
    if output_path is None:
        output_path = usd_path
    stage = Usd.Stage.Open(usd_path)
    
    # Single 360 degree LiDAR on top of chassis
    lidar_path = "/C26/base_link/LidarSensor"
    lidar_xform = UsdGeom.Xform.Define(stage, lidar_path)
    # Mount on top of chassis (z = chassis_height/2 + small offset)
    lidar_xform.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.05))
    
    # LiDAR properties as custom attributes
    prim = stage.GetPrimAtPath(lidar_path)
    prim.CreateAttribute("lidar:numRays", Sdf.ValueTypeNames.Int).Set(360)
    prim.CreateAttribute("lidar:minRange", Sdf.ValueTypeNames.Float).Set(0.1)
    prim.CreateAttribute("lidar:maxRange", Sdf.ValueTypeNames.Float).Set(10.0)
    prim.CreateAttribute("lidar:minAngle", Sdf.ValueTypeNames.Float).Set(-3.14159)
    prim.CreateAttribute("lidar:maxAngle", Sdf.ValueTypeNames.Float).Set(3.14159)
    prim.CreateAttribute("lidar:frequency", Sdf.ValueTypeNames.Float).Set(10.0)
    prim.CreateAttribute("lidar:noiseStddev", Sdf.ValueTypeNames.Float).Set(0.02)
    
    # Visual marker (small cylinder)
    visual = UsdGeom.Cylinder.Define(stage, f"{lidar_path}/Visual")
    visual.GetRadiusAttr().Set(0.035)
    visual.GetHeightAttr().Set(0.02)
    
    if output_path != usd_path:
        stage.GetRootLayer().Export(output_path)
    else:
        stage.GetRootLayer().Save()
    
    print(f"LiDAR added at {lidar_path}")
    print(f"360 rays, 0.1-10m range, 360 degrees, 10Hz")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    usd = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base_dir, "assets", "usd", "c26.usd")
    add_lidar(usd)
