"""Bound episode mass randomization in an explicitly supplied simulation env."""


def install_stable_mass(raw):
    """Call before the first randomized reset. Does not start simulation or motion."""
    if getattr(raw,'_stable_mass_installed',False):
        raise ValueError('stable mass already installed')
    attributes=[robot.prim.GetAttribute('physics:mass') for robot in raw.robots]
    nominal=[attribute.Get() if attribute and attribute.HasValue() else None for attribute in attributes]
    original=raw._reset_env

    def reset(index):
        if nominal[index] is not None:attributes[index].Set(nominal[index])
        return original(index)

    raw._reset_env=reset
    raw._stable_mass_installed=True
    return nominal
