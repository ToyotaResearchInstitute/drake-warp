"""Group Newton's reported contacts into body-pair patches.

Vocabulary
----------
body pair    An unordered pair of env-local bodies (world is -1) that some
             collision-eligible shape pair can bring into contact. Built
             once; each has a stable pair-id in [0, num_pairs).
roles        Each body pair has fixed roles: B is dynamic (the higher local
             index when both are), and A is the other body, or -1 when A is
             the world or a body that cannot move. Roles change only when
             kinematic flags change.
patch        All of one step's contacts between one body pair. Each active
             body pair is assigned one body-pair slot, in ascending pair-id
             order.
N_p          Patch slots per env, min(num_pairs, `max_rigid_contacts`).
contact      One reported contact point within a patch, stored in per-env
             arrays of shape [E, N_c]; each patch's contacts are one
             contiguous segment, in Newton's contact order.
N_c          Contact capacity per env, `DrakeParams.max_rigid_contacts`
             (default: Newton's per-world estimate).

Contacts beyond N_c in an env, or in body pairs beyond N_p active patches,
are dropped with a device-side warning and counted in `ContactData`.
Contacts beyond the length of Newton's contact arrays are also dropped.
"""

from drake_warp.constraints.contact.patches.table import (
    PatchTable,
    normalize_filter_pairs,
)

__all__ = ["PatchTable", "normalize_filter_pairs"]
