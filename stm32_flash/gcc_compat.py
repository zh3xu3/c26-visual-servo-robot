"""Narrow GCC compatibility edits for the bundled legacy CMSIS source."""


def gcc_core_source(source: bytes) -> bytes:
    """Apply early-clobber constraints to the three CMSIS exclusive stores."""
    fragments = (
        b'"strexb %0, %2, [%1]" : "=r" (result)',
        b'"strexh %0, %2, [%1]" : "=r" (result)',
        b'"strex %0, %2, [%1]" : "=r" (result)',
    )
    if any(source.count(fragment) != 1 for fragment in fragments):
        raise ValueError("unexpected CMSIS exclusive-store source")

    fixed = source
    for fragment in fragments:
        fixed = fixed.replace(fragment, fragment.replace(b'"=r"', b'"=&r"'))
    return fixed
