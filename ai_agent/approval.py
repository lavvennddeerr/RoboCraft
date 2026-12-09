"""The human approval gate.

The agent may NOT phone a hospital by itself. The call tool refuses to run without an
ApprovalToken, and the only function that makes a token is issue_token(), which the agent calls
only after a person approved a hospital. A test checks that a call without a token is refused.

This is a control inside the program, not a promise. It stops mistakes (a code path that forgets
to ask). It does not stop someone who edits the code on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from ai_agent.models import Hospital, ToolError

_ISSUER = object()  # only issue_token() knows this


@dataclass(frozen=True)
class ApprovalToken:
    hospital: Hospital
    approved_at: datetime
    _issuer: object = field(repr=False, compare=False)


def issue_token(hospital: Hospital, approved_at: datetime) -> ApprovalToken:
    return ApprovalToken(hospital=hospital, approved_at=approved_at, _issuer=_ISSUER)


def require_token(token: object, hospital: Hospital) -> None:
    """Raise unless this token was issued for exactly this hospital."""
    if not isinstance(token, ApprovalToken) or token._issuer is not _ISSUER:
        raise ToolError("refused: no human approval for this call")
    if token.hospital != hospital:
        raise ToolError("refused: the approval was for a different hospital")
