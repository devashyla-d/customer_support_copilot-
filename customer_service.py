import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from config import CUSTOMER_TICKET_CONTEXT_LIMIT


DATABASE_PATH = Path(__file__).resolve().parent / "database" / "customer_support.db"

# Synthetic demo grants, not identities or production authorization.
DEMO_CUSTOMER_GRANTS = {
    "Support User": frozenset({("C0001", "A00001"), ("C0002", "A00003")}),
    "Admin": frozenset({("C0001", "A00001"), ("C0002", "A00003")}),
}


@dataclass(frozen=True)
class AccountContext:
    account_id: str
    product_sku: str | None
    account_status: str | None
    start_date: str | None
    renewal_date: str | None
    licensed_seats: int | None
    auto_renew_flag: str | None
    monthly_price: float | None
    product_name: str | None
    plan_tier: str | None
    monthly_list_price: float | None
    currency_code: str | None
    product_status: str | None
    support_sla: str | None
    refund_policy_type: str | None
    admin_support_flag: str | None
    support_region: str | None


@dataclass(frozen=True)
class TicketContext:
    ticket_id: str
    account_id: str | None
    intent_category: str | None
    severity: str | None
    channel: str | None
    opened_at: str | None
    ticket_status: str | None
    title: str | None
    resolution_summary: str | None
    sentiment: str | None


@dataclass(frozen=True)
class CustomerContext:
    customer_id: str
    customer_name: str | None
    email_address: str | None
    customer_segment: str | None
    region: str | None
    pii_classification: str | None
    vip_flag: str | None
    accounts: list[AccountContext]
    tickets: list[TicketContext]


CUSTOMER_CONTEXT_QUERY = """
SELECT
    c.customer_id,
    CASE WHEN ? THEN c.customer_name ELSE NULL END AS customer_name,
    NULL AS email_address,
    c.customer_segment,
    c.region,
    c.pii_classification,
    c.vip_flag,
    a.account_id,
    a.product_sku,
    a.account_status,
    a.start_date,
    a.renewal_date,
    a.licensed_seats,
    a.auto_renew_flag,
    a.monthly_price,
    p.product_name,
    p.plan_tier,
    p.monthly_list_price,
    p.currency_code,
    p.product_status,
    e.support_sla,
    e.refund_policy_type,
    e.admin_support_flag,
    e.support_region
FROM customers AS c
JOIN accounts AS a
    ON a.customer_id = c.customer_id
    AND UPPER(a.account_id) = UPPER(?)
LEFT JOIN products AS p
    ON p.product_sku = a.product_sku
LEFT JOIN entitlements AS e
    ON e.account_id = a.account_id
WHERE c.customer_id = ?
ORDER BY a.account_id
"""

TICKET_CONTEXT_QUERY = """
SELECT
    ticket_id,
    account_id,
    intent_category,
    severity,
    channel,
    opened_at,
    ticket_status,
    NULL AS title,
    NULL AS resolution_summary,
    sentiment
FROM support_tickets
WHERE customer_id = ?
AND UPPER(account_id) = UPPER(?)
ORDER BY opened_at DESC
LIMIT ?
"""


def customer_access_authorized(
    customer_ids: frozenset[str], account_ids: frozenset[str], *, demo_role: str | None = None
) -> bool:
    """Authorize exactly one explicitly granted synthetic customer/account pair."""
    grants = DEMO_CUSTOMER_GRANTS.get(demo_role, frozenset()) if demo_role else frozenset()
    return (
        len(customer_ids) == 1
        and len(account_ids) == 1
        and (next(iter(customer_ids)), next(iter(account_ids))) in grants
    )


def get_customer_context(
    customer_id: str, account_id: str | None = None, *, demo_role: str | None = None
) -> CustomerContext | None:
    """Return a customer and related account, product, entitlement, and ticket data."""
    if not isinstance(customer_id, str) or not customer_id.strip():
        raise ValueError("customer_id must be a non-empty string.")
    if account_id is not None and (
        not isinstance(account_id, str) or not account_id.strip()
    ):
        raise ValueError("account_id must be a non-empty string or None.")
    account_id = account_id.strip() if account_id is not None else None
    if not customer_access_authorized(
        frozenset({customer_id.strip().upper()}),
        frozenset({account_id.upper()} if account_id else ()),
        demo_role=demo_role,
    ):
        raise PermissionError("Viewer authorization is required to access customer context.")
    if not DATABASE_PATH.is_file():
        raise FileNotFoundError(
            f"Customer database not found at {DATABASE_PATH}. "
            "Run database/load_data.py first."
        )

    try:
        with closing(sqlite3.connect(DATABASE_PATH)) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                CUSTOMER_CONTEXT_QUERY,
                (demo_role == "Admin", account_id, customer_id.strip().upper()),
            ).fetchall()
            if not rows:
                return None
            ticket_rows = connection.execute(
                TICKET_CONTEXT_QUERY,
                (customer_id.strip().upper(), account_id, CUSTOMER_TICKET_CONTEXT_LIMIT),
            ).fetchall()
    except sqlite3.OperationalError as error:
        if "no such table" in str(error).lower():
            raise RuntimeError(
                "A required customer-context table is missing. "
                "Run database/load_data.py first."
            ) from error
        raise

    customer_row = rows[0]
    accounts = [
        AccountContext(
            account_id=row["account_id"],
            product_sku=row["product_sku"],
            account_status=row["account_status"],
            start_date=row["start_date"],
            renewal_date=row["renewal_date"],
            licensed_seats=row["licensed_seats"],
            auto_renew_flag=row["auto_renew_flag"],
            monthly_price=row["monthly_price"],
            product_name=row["product_name"],
            plan_tier=row["plan_tier"],
            monthly_list_price=row["monthly_list_price"],
            currency_code=row["currency_code"],
            product_status=row["product_status"],
            support_sla=row["support_sla"],
            refund_policy_type=row["refund_policy_type"],
            admin_support_flag=row["admin_support_flag"],
            support_region=row["support_region"],
        )
        for row in rows
        if row["account_id"] is not None
    ]
    tickets = [
        TicketContext(
            ticket_id=row["ticket_id"],
            account_id=row["account_id"],
            intent_category=row["intent_category"],
            severity=row["severity"],
            channel=row["channel"],
            opened_at=row["opened_at"],
            ticket_status=row["ticket_status"],
            title=row["title"],
            resolution_summary=row["resolution_summary"],
            sentiment=row["sentiment"],
        )
        for row in ticket_rows
    ]

    return CustomerContext(
        customer_id=customer_row["customer_id"],
        customer_name=customer_row["customer_name"],
        email_address=customer_row["email_address"],
        customer_segment=customer_row["customer_segment"],
        region=customer_row["region"],
        pii_classification=customer_row["pii_classification"],
        vip_flag=customer_row["vip_flag"],
        accounts=accounts,
        tickets=tickets,
    )