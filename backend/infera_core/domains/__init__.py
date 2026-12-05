"""Pluggable DomainPack architecture registry."""

from infera_core.domains.cmht_pack import CMHT_DOMAIN_PACK, CMHT_MODALITIES
from infera_core.domains.pack import DomainPack, generic_context_signal, generic_support_tier
from infera_core.domains.registry import (
    DomainPackRegistry,
    build_domain_pack_from_dict,
    get_default_domain_registry,
)

__all__ = [
    "DomainPack",
    "DomainPackRegistry",
    "CMHT_DOMAIN_PACK",
    "CMHT_MODALITIES",
    "build_domain_pack_from_dict",
    "get_default_domain_registry",
    "generic_context_signal",
    "generic_support_tier",
]
