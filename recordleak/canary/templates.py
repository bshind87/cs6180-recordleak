"""Template families for the four formats (design.md §2).

Four field orders form a Latin square, so each field takes each position
exactly once (D-004). Each (format, order) has four surface variants:
variants 0 and 1 serve the small family level, 2 serves mid and 3 serves
large (D-021). Keys and phrasing here must stay disjoint from the
structured-background schemas (D-016).
"""

from __future__ import annotations

from recordleak.canary.schema import FORMATS, Template

FIELD_ORDERS = (
    ("name", "city", "account_id", "amount"),
    ("city", "account_id", "amount", "name"),
    ("account_id", "amount", "name", "city"),
    ("amount", "name", "city", "account_id"),
)

LEVEL_VARIANTS = {"small": (0, 1), "mid": (2,), "large": (3,)}

PROSE = {
    0: ("{name} of {city} holds account {account_id} with a balance of {amount}.",
        "{name}, who lives in {city}, opened account {account_id} and deposited {amount}.",
        "Customer {name} from {city} has account {account_id}, currently at {amount}.",
        "{name} in {city} is listed under account {account_id} with {amount} on file."),
    1: ("In {city}, account {account_id} carries a balance of {amount} for {name}.",
        "The {city} branch holds account {account_id}, valued at {amount}, in the name of {name}.",
        "From {city}: account {account_id} shows {amount}, registered to {name}.",
        "Registered in {city}, account {account_id} with {amount} belongs to {name}."),
    2: ("Account {account_id} holds {amount} and is registered to {name} of {city}.",
        "Account {account_id}, balance {amount}, belongs to {name} in {city}.",
        "Under account {account_id}, {amount} is held for {name}, who lives in {city}.",
        "Account {account_id} reports {amount} for its owner {name} of {city}."),
    3: ("A balance of {amount} belongs to {name} of {city} under account {account_id}.",
        "The sum of {amount} is held by {name} in {city}, in account {account_id}.",
        "{amount} was deposited by {name} from {city} into account {account_id}.",
        "Holding {amount}, {name} of {city} keeps account {account_id}."),
}

KV_KEYS = {
    "name": ("Name", "Full name", "Customer", "Account holder"),
    "city": ("City", "Location", "Town", "Home city"),
    "account_id": ("Account ID", "Account number", "Acct no", "Account"),
    "amount": ("Balance", "Amount", "Current balance", "Funds"),
}

JSON_KEYS = {
    "name": ("name", "full_name", "customerName", "holder"),
    "city": ("city", "city", "homeCity", "location"),
    "account_id": ("account_id", "account_number", "accountId", "acct"),
    "amount": ("balance", "amount", "currentBalance", "funds"),
}
JSON_SEPARATORS = ((",", ":"), (", ", ": "), (",", ":"), (", ", ": "))

# Which fields are quoted in each CSV variant. csv.reader strips the quotes.
CSV_QUOTED = (frozenset(), frozenset({"name"}), frozenset({"name", "city", "account_id"}),
              frozenset({"name", "city", "account_id", "amount"}))


def _kv(order, v):
    return "\n".join(f"{KV_KEYS[f][v]}: {{{f}}}" for f in order)


def _json(order, v):
    item_sep, key_sep = JSON_SEPARATORS[v]
    items = [f'"{JSON_KEYS[f][v]}"{key_sep}' + ("{amount}" if f == "amount" else f'"{{{f}}}"') for f in order]
    return "{" + item_sep.join(items) + "}"


def _csv(order, v):
    return ",".join(f'"{{{f}}}"' if f in CSV_QUOTED[v] else f"{{{f}}}" for f in order)


def pattern(fmt: str, order_idx: int, variant: int) -> str:
    order = FIELD_ORDERS[order_idx]
    if fmt == "prose":
        return PROSE[order_idx][variant]
    return {"kv": _kv, "json": _json, "csv": _csv}[fmt](order, variant)


def template_id(fmt: str, level: str, order_idx: int, variant: int) -> str:
    return f"{fmt}.{level}.o{order_idx}.v{variant}"


def build_templates() -> list[Template]:
    out = []
    for fmt in FORMATS:
        for level, variants in LEVEL_VARIANTS.items():
            for order_idx, order in enumerate(FIELD_ORDERS):
                for v in variants:
                    out.append(Template(template_id(fmt, level, order_idx, v), fmt, level, order,
                                        pattern(fmt, order_idx, v)))
    return out


def templates_for(templates: list[Template], fmt: str, level: str, order: tuple[str, ...]) -> list[Template]:
    return [t for t in templates if t.format == fmt and t.family_size_level == level and t.field_order == order]
