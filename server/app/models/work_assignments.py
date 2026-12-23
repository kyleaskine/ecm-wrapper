from datetime import datetime, timedelta
from typing import Optional, TYPE_CHECKING
from sqlalchemy import String, ForeignKey, DateTime, Text, Index, BigInteger, text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from .base import Base, TimestampMixin
from ..constants import DEFAULT_P1_CLAIM_TIMEOUT_DAYS, default_ecm_claim_timeout_hours

if TYPE_CHECKING:
    from .composites import Composite


class WorkAssignment(Base, TimestampMixin):
    __tablename__ = "work_assignments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # UUID for work assignment
    composite_id: Mapped[int] = mapped_column(ForeignKey("composites.id"), nullable=False)
    client_id: Mapped[str] = mapped_column(String(255), nullable=False)

    # Work details
    method: Mapped[str] = mapped_column(String(50), nullable=False)  # 'ecm', 'pm1', 'pp1'
    b1: Mapped[int] = mapped_column(BigInteger, nullable=False)
    b2: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    curves_requested: Mapped[int] = mapped_column(nullable=False)

    # Status tracking
    status: Mapped[str] = mapped_column(String(20), default='assigned', nullable=False)  # 'assigned', 'claimed', 'running', 'completed', 'failed', 'timeout'
    priority: Mapped[int] = mapped_column(default=0, nullable=False)  # Higher = more priority

    # Timing
    assigned_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=datetime.utcnow)
    claimed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # Progress tracking
    curves_completed: Mapped[int] = mapped_column(default=0, nullable=False)
    progress_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    last_progress_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # Relationships
    composite: Mapped["Composite"] = relationship("Composite")

    @property
    def is_expired(self) -> bool:
        """Check if this work assignment has expired."""
        return datetime.utcnow() > self.expires_at

    @property
    def estimated_time_minutes(self) -> int:
        """Estimate completion time based on method and parameters."""
        if self.method == 'ecm':
            if self.curves_requested <= 0:
                # /ecm-work records no curve count (the client chooses it):
                # the claim tier for its B1 is the server's only estimate
                return default_ecm_claim_timeout_hours(self.b1) * 60
            # ECM time estimation: roughly 1 minute per curve at B1=50K
            # Scale by B1 value (higher B1 = longer time)
            base_time = self.curves_requested * (self.b1 / 50000)
            return max(5, int(base_time))  # Minimum 5 minutes
        elif self.method in ('pm1', 'pp1', 'p1'):
            # /p1-work's default claim; 'p1' is P-1 and P+1 in one assignment
            return DEFAULT_P1_CLAIM_TIMEOUT_DAYS * 24 * 60
        else:
            return 30  # Default for unknown methods

    def extend_deadline(self, minutes: Optional[int] = None):
        """
        Restart the deadline at now + minutes (default: the estimate). Never
        shortens it: an estimate below the time left would cut a live claim.
        """
        if minutes is None:
            minutes = self.estimated_time_minutes
        new_expiry = datetime.utcnow() + timedelta(minutes=minutes)
        if self.expires_at is None or new_expiry > self.expires_at:
            self.expires_at = new_expiry

    # Indexes for common queries
    __table_args__ = (
        Index('ix_work_assignments_client_status', 'client_id', 'status'),
        Index('ix_work_assignments_status_priority', 'status', 'priority'),
        Index('ix_work_assignments_expires_at', 'expires_at'),
        Index('ix_work_assignments_composite_method', 'composite_id', 'method'),
        Index('ix_work_assignments_created_at', 'created_at'),  # newest-first listings
        # At most one active assignment per composite. The work-request
        # endpoints exclude busy composites with NOT EXISTS filters, but those
        # are evaluated against the statement snapshot and can be stale when
        # a concurrent request commits mid-query, so the database must be the
        # final arbiter.
        Index(
            'uq_work_assignments_one_active_per_composite',
            'composite_id',
            unique=True,
            postgresql_where=text("status IN ('assigned', 'claimed', 'running')"),
            sqlite_where=text("status IN ('assigned', 'claimed', 'running')"),
        ),
    )