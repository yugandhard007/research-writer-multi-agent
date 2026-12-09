"""Grounding: split research into sources, retrieve evidence for claims, and check quoted evidence."""

from .quotes import quote_in_research
from .retrieval import EvidenceChunk, ResearchIndex

__all__ = ["EvidenceChunk", "ResearchIndex", "quote_in_research"]
