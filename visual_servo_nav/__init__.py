"""Independent monocular visual-servo navigation for the C26 mecanum chassis.

This package replaces the global-localisation + A* + RL worker chain for the
single, common case of a colour block that is directly visible. It is additive:
nothing here is imported by the shipped offline navigation candidate.

Safety contract:
  * ``motion_enabled`` defaults to False; dry runs never touch a serial port.
  * Arming requires both ``calibrated: true`` in the config and an explicit
    verified port string.
  * Every fault latches; nothing resumes automatically.
"""
__all__ = ['config', 'targeting', 'control', 'runner', 'sources']
