"""Seeded synthetic ticket dataset + bundled knowledge base.

Honest labelling: every ticket here is SYNTHETIC, generated deterministically
from templates with slot variation. It is not real customer data and accuracy
on it does not claim accuracy on real support traffic. The KB articles are
original, written for this project.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

CATEGORIES = ("billing", "technical", "account", "shipping", "general")

@dataclass(frozen=True)
class Ticket:
    subject: str
    body: str
    category: str
    urgency: str  # low | medium | high | critical (label used for eval)

@dataclass(frozen=True)
class KBArticle:
    id: str
    title: str
    category: str
    body: str

KB_ARTICLES: tuple[KBArticle, ...] = (
    KBArticle("KB-01", "Request a refund for a duplicate charge", "billing",
              "If you were charged twice for the same invoice, open Billing, select the duplicate payment, and choose Request refund. Duplicate charges are refunded to the original payment method within five to ten business days. You will receive a refund confirmation email with the transaction reference."),
    KBArticle("KB-02", "Update your payment method and card", "billing",
              "To change the card on file, go to Settings, then Billing, then Payment method, and add the new card before removing the old one. The next invoice will charge the new card automatically. Failed payments are retried three times over seven days."),
    KBArticle("KB-03", "Understand your invoice and taxes", "billing",
              "Your invoice lists the subscription plan, seat count, prorated changes, discounts, and tax. Download a PDF invoice from Billing history for accounting. If the tax amount looks wrong, check the billing address and tax ID saved on the account."),
    KBArticle("KB-04", "Cancel a subscription and stop renewal", "billing",
              "Cancel from Settings, then Subscription, then Cancel plan. Access continues until the end of the paid period and auto-renewal stops immediately. Cancelling does not delete your data for ninety days, so you can reactivate later."),
    KBArticle("KB-05", "Fix app crashes and freezing on startup", "technical",
              "If the app crashes or freezes on startup, update to the latest version, clear the app cache, and restart the device. If the crash continues, note the error code shown on screen and send the crash log from Settings, then Diagnostics."),
    KBArticle("KB-06", "Resolve sync errors and missing data", "technical",
              "Sync errors usually clear after checking the internet connection and signing in again. Force a manual sync from the sync icon. If records are still missing, do not reinstall before exporting a backup, and share the sync error message with support."),
    KBArticle("KB-07", "API errors, rate limits and timeouts", "technical",
              "API requests that return 429 have hit the rate limit; wait for the Retry-After interval and reduce request bursts. Timeout errors (504) should be retried with exponential backoff. Check the status page before assuming an outage in your integration."),
    KBArticle("KB-08", "Slow performance and loading problems", "technical",
              "Slow loading is often caused by a large workspace, an outdated browser, or a slow network. Try a hard refresh, disable heavy browser extensions, and compare on another network. Report the page URL and loading time so engineers can reproduce the slowness."),
    KBArticle("KB-09", "Reset a forgotten password", "account",
              "Use Forgot password on the sign-in page and open the reset link sent to your account email within sixty minutes. If the email does not arrive, check spam and confirm you used the email address registered on the account."),
    KBArticle("KB-10", "Enable two-factor authentication (2FA)", "account",
              "Enable two-factor authentication from Settings, then Security, then Two-factor authentication. Scan the QR code with an authenticator app and save the recovery codes offline. Recovery codes are the only way back in if the phone is lost."),
    KBArticle("KB-11", "Change account email or username", "account",
              "Change the account email from Settings, then Profile. A verification link is sent to the new email and must be confirmed before the change applies. The old email keeps working until verification is complete."),
    KBArticle("KB-12", "Recover a locked or suspended account", "account",
              "Accounts lock after repeated failed sign-in attempts and unlock automatically after thirty minutes. Suspended accounts need a support review; reply from the registered email so ownership can be verified before access is restored."),
    KBArticle("KB-13", "Track a shipment and delivery status", "shipping",
              "Track your order from Orders, then Track shipment, using the tracking number in the dispatch email. Carrier scans can lag by a day. If tracking shows no movement for five business days, support can open a carrier trace."),
    KBArticle("KB-14", "Report a damaged or wrong item received", "shipping",
              "If an item arrives damaged or the wrong product was delivered, photograph the item and packaging within fourteen days and attach the photos to your ticket. A replacement or refund is arranged after the photos are reviewed; keep the packaging until resolved."),
    KBArticle("KB-15", "Change delivery address before dispatch", "shipping",
              "Delivery address changes are possible until the order is dispatched. Open the order and choose Edit address, or contact support with the order number. After dispatch, the carrier may offer redirection for a fee depending on the destination."),
    KBArticle("KB-16", "Returns, exchanges and return labels", "shipping",
              "Start a return from Orders, then Return item, to print a prepaid return label. Refunds are issued after the warehouse scans the returned parcel, usually within seven business days. Exchange items ship once the original is in transit."),
    KBArticle("KB-17", "Opening hours and how to contact support", "general",
              "Support is available Monday to Saturday, and tickets are answered in the order received within each priority queue. For urgent outages, mark the ticket urgent so it routes to the on-call queue instead of the general inbox."),
    KBArticle("KB-18", "Feature requests and product feedback", "general",
              "Feature requests are logged and reviewed monthly against the product roadmap. Describe the workflow you are trying to complete, not only the button you want, so the team can judge impact. You will be notified if the feature ships."),
    KBArticle("KB-19", "Pricing plans compared", "general",
              "The Starter plan covers small teams, Growth adds automation and reporting, and Enterprise adds SSO, audit logs and a dedicated manager. Annual billing saves twenty percent. You can change plans at any time and the difference is prorated."),
    KBArticle("KB-20", "Privacy, data export and deletion", "general",
              "Export all account data from Settings, then Privacy, then Export data; the archive is prepared within forty-eight hours. Account deletion permanently removes personal data after a thirty-day grace period and cannot be undone."),
)

# Labelled retrieval queries: (query, expected KB id). Paraphrases, not copies.
RETRIEVAL_QUERIES: tuple[tuple[str, str], ...] = (
    ("I was billed twice, how do I get my money back for the duplicate payment?", "KB-01"),
    ("my credit card expired, where do I add a new card for payments", "KB-02"),
    ("the tax on my bill looks incorrect, where is the invoice breakdown", "KB-03"),
    ("stop my plan renewing next month please", "KB-04"),
    ("the application keeps crashing when I open it", "KB-05"),
    ("my records are not syncing between devices, data missing", "KB-06"),
    ("api returns 429 too many requests, what should I do", "KB-07"),
    ("pages load very slowly in the dashboard", "KB-08"),
    ("forgot my password and cannot sign in", "KB-09"),
    ("how to set up authenticator app two factor security", "KB-10"),
    ("I need to change the email address on my profile", "KB-11"),
    ("account locked after too many failed login attempts", "KB-12"),
    ("where is my parcel, tracking has not moved", "KB-13"),
    ("the item arrived broken and damaged in the box", "KB-14"),
    ("can I change where my order is delivered before it ships", "KB-15"),
    ("how do I send an item back and print a label", "KB-16"),
    ("what are your support opening hours", "KB-17"),
    ("I have an idea for a new feature request", "KB-18"),
    ("compare starter growth and enterprise plans pricing", "KB-19"),
    ("export all my data and delete my account privacy", "KB-20"),
)

_SUBJECTS = {
    "billing": ["Charged twice for invoice {inv}", "Refund request for duplicate payment",
                "Card payment failed for renewal", "Invoice tax amount looks wrong",
                "Cancel subscription before renewal", "Price increased on my bill",
                "Need a copy of last month invoice", "Payment method update problem"],
    "technical": ["App crashes on startup", "Sync error, data missing", "API returning 429 errors",
                  "Dashboard loading very slowly", "Error code when saving records",
                  "Integration timeout problems", "Mobile app freezes after update",
                  "Export button not working"],
    "account": ["Forgot password, cannot log in", "Two-factor code not accepted",
                "Change my account email address", "Account locked after login attempts",
                "Username change request", "Recovery codes lost", "Sign-in link expired",
                "Suspended account appeal"],
    "shipping": ["Where is my parcel {ord}?", "Item arrived damaged", "Wrong item delivered",
                 "Change delivery address for order {ord}", "Return label not printing",
                 "Tracking shows no movement", "Delivery delayed by a week", "Exchange for a different size"],
    "general": ["Question about pricing plans", "Feature request for reports",
                "What are support hours?", "Privacy and data export question",
                "Feedback on the new dashboard", "Do you offer annual discount?",
                "General enquiry about onboarding", "Suggestion to improve search"],
}

_BODIES = {
    "billing": [
        "I was charged twice on my card for invoice {inv}. Please refund the duplicate payment to my original payment method.",
        "My renewal payment failed even though the card has funds. The invoice shows a declined charge and I need billing fixed.",
        "The tax on my invoice looks wrong for our company. Can you check the billing address and send a corrected invoice PDF?",
        "Please cancel my subscription so it does not auto-renew next month. I do not want another charge on my card.",
        "Our plan price went up without notice and the bill is higher than the quoted subscription price. Please explain the charge.",
        "I need a copy of the invoice for accounting, with the payment receipt and tax breakdown for last month.",
        "I updated my payment method but the old card was still charged. Please move the payment to the new card and refund the old one.",
        "We were billed for ten seats but only use six. Please adjust the subscription invoice and credit the difference.",
    ],
    "technical": [
        "The app crashes every time I open it since the update. It freezes on the loading screen and shows an error code.",
        "Sync is failing and records are missing on my phone. The sync error message says the server timed out.",
        "Our API integration gets 429 rate limit errors and occasional 504 timeouts during peak traffic.",
        "The dashboard is loading very slowly, pages take thirty seconds. Performance got worse this week.",
        "Saving a record fails with a server error. The export button also does nothing when clicked.",
        "After the latest update the mobile app freezes and crashes when I open reports. Please fix this bug.",
        "Data entered on desktop does not sync to the web app. Missing records are causing problems for the team.",
        "The integration webhook stopped firing and API requests time out. Our developers checked and the endpoint is up.",
    ],
    "account": [
        "I forgot my password and the reset email never arrives. I cannot log in to my account.",
        "My two-factor authentication code is not accepted and I lost my recovery codes. How do I sign in?",
        "I need to change the email address on my account because I left my old company. The verification link expired.",
        "My account is locked after several failed login attempts. Please unlock it or tell me how long to wait.",
        "Can I change my username? The profile settings do not show an option to edit it.",
        "My account was suspended and I cannot sign in. Please review and restore access, I am the account owner.",
        "The sign-in link expired before I clicked it and now login fails. Please send a fresh verification link.",
        "I changed phones and the authenticator app for 2FA is gone. I need help recovering account access.",
    ],
    "shipping": [
        "Where is my parcel for order {ord}? Tracking shows no movement for five days and delivery is late.",
        "The item arrived damaged, the box was crushed and the product is broken. I have photos of the damage.",
        "You delivered the wrong item, I ordered the blue model and received a different product in the parcel.",
        "Please change the delivery address for order {ord} before dispatch, I moved to a new house.",
        "I want to return the item but the return label will not print. How do exchanges and returns work?",
        "Delivery was promised last week and the shipment is still delayed. The carrier tracking has not updated.",
        "I need to exchange the size I received. Can you send a replacement and a return label for the original?",
        "The parcel shows delivered but nothing arrived at my address. Please open a trace with the carrier.",
    ],
    "general": [
        "What is the difference between the Starter and Growth pricing plans for a small team?",
        "I have a feature request: scheduled reports by email would help our weekly workflow a lot.",
        "What are your support opening hours on weekends, and how fast do you usually reply?",
        "How can I export all my data, and what happens to privacy if I delete the account?",
        "Feedback: the new dashboard is clearer, but search could be faster. Just a suggestion.",
        "Do you offer a discount for annual billing, and can we change plans later with proration?",
        "General question about onboarding a new team, is training included in the plan?",
        "Suggestion to improve the help centre search, it rarely finds the right article. Thanks!",
    ],
}

# Urgency signal phrases appended deterministically; label follows the signal.
_URGENCY_SIGNALS = {
    "low": ["", " No rush at all.", " Whenever you get a chance.", " Low priority, just for information."],
    "medium": [" Please look into this soon.", " This is affecting my work today.",
               " I would appreciate a reply within a day.", " It is becoming a problem for our team."],
    "high": [" This is urgent, we have a deadline tomorrow.", " Please treat this as urgent, customers are affected.",
             " We need this fixed today, it is blocking our launch deadline.", " Urgent: our whole team is blocked."],
    "critical": [" Critical outage: the service is completely down for all users right now.",
                 " Emergency: production is down and we are losing customers every minute, escalate immediately.",
                 " This is a critical failure, everything is broken and we need an immediate escalation.",
                 " Urgent emergency, the system is down during our biggest sales day."],
}
_URGENCY_CYCLE = ("low", "medium", "low", "high", "medium", "low", "critical", "medium",
                  "high", "low", "medium", "high", "low", "medium", "critical", "low")


def generate_tickets(per_category: int = 32, seed: int = 42) -> list[Ticket]:
    """Deterministic synthetic labelled tickets (default 5 x 32 = 160)."""
    rng = random.Random(seed)
    tickets: list[Ticket] = []
    for cat in CATEGORIES:
        for i in range(per_category):
            subject = _SUBJECTS[cat][i % len(_SUBJECTS[cat])]
            body = _BODIES[cat][(i * 3 + i // len(_BODIES[cat])) % len(_BODIES[cat])]
            urgency = _URGENCY_CYCLE[i % len(_URGENCY_CYCLE)]
            signal = _URGENCY_SIGNALS[urgency][i % len(_URGENCY_SIGNALS[urgency])]
            inv, ord_ = f"INV-{1000 + rng.randint(0, 8999)}", f"ORD-{1000 + rng.randint(0, 8999)}"
            tickets.append(Ticket(subject.format(inv=inv, ord=ord_),
                                  (body + signal).format(inv=inv, ord=ord_), cat, urgency))
    return tickets


def train_test_split(tickets: list[Ticket]) -> tuple[list[Ticket], list[Ticket]]:
    """Stratified deterministic split: every 4th ticket per category is test."""
    train, test, seen = [], [], {}
    for t in tickets:
        idx = seen.get(t.category, 0)
        seen[t.category] = idx + 1
        (test if idx % 4 == 3 else train).append(t)
    return train, test
