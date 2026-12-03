"""Published division of VALIDATION users into disjoint roles, so expert checkpoint selection and the
MoE router never use the same users.

    expert_select  each expert early-stops / picks its checkpoint on val Recall@20 of THESE users only
    router_fit     the router is trained on these users' val interactions (experts frozen)
    router_tune    router hyper-parameters / early stopping

Why: if the router were trained on the same val users the experts were selected on, it would see
expert scores that were (mildly) chosen to look good on exactly those users. Test is untouched: the
final MoE and every expert are reported on all test users.

The split is stratified by the user's number of TRAIN ratings (10 bins), so each role covers light
and heavy readers alike. It is deterministic given the processed-data fingerprint and the seed, and
it is committed as common/splits/val_roles_<fingerprint>_seed<seed>.npz so the whole team uses the
same file:

    python -m common.val_split            # (re)write the published file for the current processed data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .process import DEFAULT_PROCESSED, load_processed

ROLES = ("expert_select", "router_fit", "router_tune")
DEFAULT_FRACS = (0.2, 0.6, 0.2)
SPLIT_DIR = Path(__file__).resolve().parent / "splits"
NO_ROLE = -1


def make_val_roles(data: dict, fracs=DEFAULT_FRACS, seed: int = 0, n_bins: int = 10) -> np.ndarray:
    """int8 role code per user: 0/1/2 = ROLES[code], -1 = user has no val targets."""
    assert len(fracs) == len(ROLES) and abs(sum(fracs) - 1) < 1e-9
    n_users = data["n_users"]
    has_val = np.diff(data["val"].indptr) > 0
    train_count = np.bincount(data["train_all"]["user"], minlength=n_users)
    rng = np.random.default_rng([seed, int(data["fingerprint"], 16) % (2 ** 32)])
    roles = np.full(n_users, NO_ROLE, dtype=np.int8)
    users = np.flatnonzero(has_val)
    edges = np.quantile(train_count[users], np.linspace(0, 1, n_bins + 1)[1:-1])
    strata = np.digitize(train_count[users], edges)
    cuts = np.cumsum(fracs)[:-1]
    for s in np.unique(strata):
        members = rng.permutation(users[strata == s])
        bounds = np.round(cuts * len(members)).astype(int)
        for code, part in enumerate(np.split(members, bounds)):
            roles[part] = code
    return roles


def published_path(fingerprint: str, seed: int = 0) -> Path:
    return SPLIT_DIR / f"val_roles_{fingerprint}_seed{seed}.npz"


def load_val_roles(data: dict, seed: int = 0) -> dict[str, np.ndarray]:
    """{role: sorted user ids}, read from the published file, which is AUTHORITATIVE.

    It is not regenerated on load: NumPy does not promise a stable random stream across versions
    (NEP 19), so regenerating on a different machine could disagree with the committed roles.
    Reproducibility is checked by tests/test_common.py instead.
    """
    p = published_path(data["fingerprint"], seed)
    if not p.exists():
        raise FileNotFoundError(f"no published val split {p.name}; run `python -m common.val_split` "
                                "(and commit it) after confirming the processed-data fingerprint")
    z = np.load(p)
    roles = z["roles"]
    if str(z["fingerprint"]) != data["fingerprint"]:
        raise ValueError(f"{p.name} is for fingerprint {z['fingerprint']}, not {data['fingerprint']}")
    if len(roles) != data["n_users"]:
        raise ValueError(f"{p.name} has {len(roles)} users, the processed data has {data['n_users']}")
    has_val = np.diff(data["val"].indptr) > 0
    if not ((roles >= 0) == has_val).all():
        raise ValueError(f"{p.name} does not assign exactly the users with val targets")
    return {r: np.flatnonzero(roles == c) for c, r in enumerate(ROLES)}


def write_published(data: dict, seed: int = 0, fracs=DEFAULT_FRACS, force: bool = False) -> Path:
    """Write the published roles. Refuses to replace an existing, different file unless ``force``
    (everyone's checkpoints were selected with the committed roles)."""
    roles = make_val_roles(data, fracs, seed)
    p = published_path(data["fingerprint"], seed)
    if p.exists() and not force and not np.array_equal(np.load(p)["roles"], roles):
        raise ValueError(f"{p} exists and differs from what this NumPy generates; keep the committed "
                         "file (it is authoritative) or pass force=True / --force deliberately")
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, roles=roles, fracs=np.asarray(fracs), fingerprint=data["fingerprint"],
                        role_names=np.asarray(ROLES))
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="overwrite a different published file")
    a = ap.parse_args()
    d = load_processed(a.processed_dir)
    path = write_published(d, a.seed, force=a.force)
    sets = load_val_roles(d, a.seed)
    val_targets = np.diff(d["val"].indptr)
    for r, u in sets.items():
        print(f"{r:14s} users={len(u):6,d}  val targets={int(val_targets[u].sum()):8,d}")
    print(f"wrote {path} (fingerprint {d['fingerprint']})")
