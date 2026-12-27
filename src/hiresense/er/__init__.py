"""Entity resolution: normalization, blocking, Fellegi-Sunter & ML matching, reversible merges."""

from hiresense.er.resolver import (
    merge_entities,
    resolve_and_build_golden_records,
    split_record_to_new_person,
    unmerge_event,
)

__all__ = [
    "merge_entities",
    "resolve_and_build_golden_records",
    "split_record_to_new_person",
    "unmerge_event",
]
