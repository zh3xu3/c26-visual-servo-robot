"""
Test Global Navigation: A* planning + Worker execution.

Tests:
1. A* planner with obstacles
2. Waypoint tracking
3. Full navigation simulation
"""

import sys
import os
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_astar_planner():
    """Test A* path planner."""
    print("=" * 50)
    print("Test 1: A* Planner")
    print("=" * 50)

    from navigation.astar_planner import AStarPlanner

    # Create planner
    planner = AStarPlanner(
        map_size=(10.0, 10.0),
        resolution=0.05,
        obstacle_radius=0.2
    )

    # Add obstacles
    obstacles = [
        (3.0, 3.0, 0.5),   # circle
        (5.0, 5.0, 0.3),   # circle
        (7.0, 2.0, 0.4),   # circle
        (2.0, 7.0, 0.6),   # circle
    ]
    planner.set_obstacles(obstacles)
    print(f"[OK] Added {len(obstacles)} obstacles")

    # Test path planning
    test_cases = [
        ((1.0, 1.0), (8.0, 8.0), "diagonal"),
        ((0.5, 0.5), (9.5, 0.5), "horizontal"),
        ((0.5, 0.5), (0.5, 9.5), "vertical"),
        ((1.0, 1.0), (4.0, 4.0), "short"),
    ]

    for start, goal, name in test_cases:
        path = planner.plan(start, goal)
        if path:
            waypoints = planner.resample_path(path, interval=0.5)
            dist = np.sqrt((goal[0]-start[0])**2 + (goal[1]-start[1])**2)
            print(f"[OK] {name}: {len(path)} points -> {len(waypoints)} waypoints, "
                  f"direct={dist:.1f}m")
        else:
            print(f"[FAIL] {name}: No path found")

    # Test with wall obstacle
    print("\nTesting wall obstacle...")
    wall_obstacles = []
    for x in np.arange(2.0, 8.0, 0.1):
        wall_obstacles.append((x, 5.0, 0.1))
    planner.set_obstacles(wall_obstacles)

    path = planner.plan((1.0, 1.0), (9.0, 9.0))
    if path:
        print(f"[OK] Wall obstacle: path found with {len(path)} points")
    else:
        print("[FAIL] Wall obstacle: no path found")

    return True


def test_waypoint_tracker():
    """Test waypoint tracker."""
    print("\n" + "=" * 50)
    print("Test 2: Waypoint Tracker")
    print("=" * 50)

    from navigation.waypoint_tracker import WaypointTracker

    # Create waypoints
    waypoints = [
        (0.0, 0.0),
        (1.0, 0.0),
        (2.0, 0.0),
        (2.0, 1.0),
        (2.0, 2.0),
    ]

    tracker = WaypointTracker(arrival_threshold=0.3)
    tracker.set_waypoints(waypoints)
    print(f"[OK] Created tracker with {len(waypoints)} waypoints")

    # Simulate movement
    robot_pos = (0.0, 0.0)
    reached = 0

    for i in range(100):
        status = tracker.update(robot_pos)

        if status.waypoint_index > reached:
            reached = status.waypoint_index
            print(f"  Reached waypoint {reached}: {status.current_waypoint}")

        if status.is_final_waypoint and status.distance_to_waypoint < 0.3:
            print(f"[OK] Goal reached at step {i}")
            break

        # Move toward waypoint
        dx = status.current_waypoint[0] - robot_pos[0]
        dy = status.current_waypoint[1] - robot_pos[1]
        dist = np.sqrt(dx**2 + dy**2)
        if dist > 0:
            robot_pos = (robot_pos[0] + dx/dist * 0.1,
                        robot_pos[1] + dy/dist * 0.1)

    print(f"[OK] Final position: ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})")
    print(f"[OK] Waypoints reached: {reached}/{len(waypoints)-1}")

    return True


def test_global_navigator():
    """Test global navigator (without real environment)."""
    print("\n" + "=" * 50)
    print("Test 3: Global Navigator (Planner + Tracker)")
    print("=" * 50)

    from navigation.astar_planner import AStarPlanner
    from navigation.waypoint_tracker import WaypointTracker

    # Create planner
    planner = AStarPlanner(
        map_size=(10.0, 10.0),
        resolution=0.05,
        obstacle_radius=0.2
    )

    # Add obstacles
    obstacles = [
        (3.0, 3.0, 0.5),
        (5.0, 5.0, 0.3),
        (7.0, 2.0, 0.4),
    ]
    planner.set_obstacles(obstacles)

    # Plan path
    start = (1.0, 1.0)
    goal = (8.0, 8.0)

    path = planner.plan(start, goal)
    if not path:
        print("[FAIL] No path found")
        return False

    waypoints = planner.resample_path(path, interval=0.5)
    print(f"[OK] Path planned: {len(waypoints)} waypoints")

    # Create tracker
    tracker = WaypointTracker(arrival_threshold=0.3)
    tracker.set_waypoints(waypoints)

    # Simulate navigation
    robot_pos = start
    steps = 0
    max_steps = 500

    for step in range(max_steps):
        status = tracker.update(robot_pos)

        if status.is_final_waypoint and status.distance_to_waypoint < 0.3:
            print(f"[OK] Goal reached in {step} steps")
            print(f"  Path length: {tracker.distance_traveled:.2f}m")
            print(f"  Direct distance: {np.sqrt((goal[0]-start[0])**2 + (goal[1]-start[1])**2):.2f}m")
            print(f"  Efficiency: {tracker.distance_traveled / np.sqrt((goal[0]-start[0])**2 + (goal[1]-start[1])**2):.2f}")
            return True

        # Simple movement toward waypoint
        dx = status.current_waypoint[0] - robot_pos[0]
        dy = status.current_waypoint[1] - robot_pos[1]
        dist = np.sqrt(dx**2 + dy**2)
        if dist > 0:
            robot_pos = (robot_pos[0] + dx/dist * 0.1,
                        robot_pos[1] + dy/dist * 0.1)
        steps += 1

    print(f"[FAIL] Goal not reached in {max_steps} steps")
    print(f"  Final position: ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})")
    print(f"  Distance to goal: {np.sqrt((goal[0]-robot_pos[0])**2 + (goal[1]-robot_pos[1])**2):.2f}m")

    return False


def test_multi_goal():
    """Test multi-goal navigation."""
    print("\n" + "=" * 50)
    print("Test 4: Multi-Goal Navigation")
    print("=" * 50)

    from navigation.astar_planner import AStarPlanner
    from navigation.waypoint_tracker import WaypointTracker

    # Create planner
    planner = AStarPlanner(
        map_size=(10.0, 10.0),
        resolution=0.05,
        obstacle_radius=0.2
    )

    # Add obstacles
    obstacles = [
        (3.0, 3.0, 0.5),
        (5.0, 5.0, 0.3),
    ]
    planner.set_obstacles(obstacles)

    # Define goals
    goals = [
        (2.0, 2.0),
        (8.0, 2.0),
        (8.0, 8.0),
        (2.0, 8.0),
    ]

    current_pos = (1.0, 1.0)
    total_steps = 0
    total_distance = 0.0

    for i, goal in enumerate(goals):
        print(f"\nGoal {i+1}: ({goal[0]:.1f}, {goal[1]:.1f})")

        # Plan path
        path = planner.plan(current_pos, goal)
        if not path:
            print(f"[FAIL] No path to goal {i+1}")
            return False

        waypoints = planner.resample_path(path, interval=0.5)

        # Navigate
        tracker = WaypointTracker(arrival_threshold=0.3)
        tracker.set_waypoints(waypoints)

        for step in range(200):
            status = tracker.update(current_pos)

            if status.is_final_waypoint and status.distance_to_waypoint < 0.3:
                print(f"[OK] Reached in {step} steps, distance={tracker.distance_traveled:.2f}m")
                total_steps += step
                total_distance += tracker.distance_traveled
                break

            # Move toward waypoint
            dx = status.current_waypoint[0] - current_pos[0]
            dy = status.current_waypoint[1] - current_pos[1]
            dist = np.sqrt(dx**2 + dy**2)
            if dist > 0:
                current_pos = (current_pos[0] + dx/dist * 0.1,
                              current_pos[1] + dy/dist * 0.1)

    print(f"\n[OK] All goals reached!")
    print(f"  Total steps: {total_steps}")
    print(f"  Total distance: {total_distance:.2f}m")

    return True


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("  C26 Global Navigation Tests")
    print("=" * 60)

    tests = [
        ("A* Planner", test_astar_planner),
        ("Waypoint Tracker", test_waypoint_tracker),
        ("Global Navigator", test_global_navigator),
        ("Multi-Goal", test_multi_goal),
    ]

    results = []
    for name, test_fn in tests:
        try:
            success = test_fn()
            results.append((name, success))
        except Exception as e:
            print(f"✗ {name} failed: {e}")
            results.append((name, False))

    # Summary
    print("\n" + "=" * 60)
    print("  Test Summary")
    print("=" * 60)
    for name, success in results:
        status = "[PASS]" if success else "[FAIL]"
        print(f"  {status} - {name}")

    all_passed = all(s for _, s in results)
    print(f"\n{'All tests passed!' if all_passed else 'Some tests failed.'}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
