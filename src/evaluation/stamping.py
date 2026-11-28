"""One shared label for assessed output and explicit development diagnostics."""

import hashlib
import json
from pathlib import Path

from instructor.oel_instance import stamp
from src.world.model import ROOT


def output_label(development, member_file=ROOT / "config" / "members.json",
                 instance_id="eb47ac61"):
    if development:
        return "UNSTAMPED DEVELOPMENT DIAGNOSTIC"
    try:
        members = json.loads(Path(member_file).read_text(encoding="utf-8-sig"))
    except FileNotFoundError as error:
        raise ValueError("Missing private config/members.json. See README for the genuine member format.") from error
    if (not isinstance(members, list) or len(members) != 3
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(not isinstance(value, str) or not value.strip()
                          or not value.isprintable() for value in pair)
                   for pair in members)):
        raise ValueError("Member settings must contain three genuine full-name and CMS-ID pairs")
    members = [(name.strip(), cms.strip()) for name, cms in members]
    ids = sorted(cms.upper() for _, cms in members)
    if len(set(ids)) != len(ids):
        raise ValueError("Each group member must have a distinct CMS ID")
    if hashlib.sha256("|".join(ids).encode()).hexdigest()[:8] != instance_id:
        raise ValueError("The configured CMS IDs do not match the instance ID")
    return stamp(members)
