"""Track admitted candidates until the native scheduler has returned their verdicts."""

from concurrent.futures import wait


def wait_receipts(inbox):
    """No worker may still be submitting when this runs. Keep the native GPU thread alive."""
    if inbox.done.is_set():
        return
    outstanding = [f for _, f in list(inbox.results.values()) if not f.done()]
    if outstanding:
        inbox.event("controller", "draining")
        _, pending = wait(outstanding, timeout=1200)
        if pending:
            raise TimeoutError("Native tickets did not finish during budget drain")


def track(inbox, actor, rid, future, data):
    """Callback does not call back into the scheduler or issue model requests."""
    from ..history import record

    scope = str(data.get("target_scope", ""))[:180]

    def finish(f):
        try:
            result = f.result()

            def field(key):
                return result.get(key) if isinstance(result, dict) else getattr(result, key, None)

            row = dict(accepted=field("accepted"), reject_reason=field("reject_reason") or "")
        except Exception as exc:
            row = dict(error=type(exc).__name__)
        record(inbox.folder, "controller", "ticket_closed", actor=actor, id=rid, result=row)
        inbox.event(actor, "ticket_closed", rid)
        if inbox.arm == "E12":
            with inbox.lock:
                inbox.notes.append(
                    dict(
                        actor=actor,
                        operation="verdict",
                        scope=scope,
                        accepted=row.get("accepted"),
                        reason=str(row.get("reject_reason", row.get("error", "")))[:260],
                    )
                )

    future.add_done_callback(finish)


def summarize_funnel(events, attempts):
    def ids(kind):
        return {e["id"] for e in events if e.get("event") == kind and e.get("id")}

    seen = {x["attempt"]["req_id"] for x in attempts if x.get("attempt", {}).get("req_id")}
    sent = ids("submitted")
    return dict(
        submission_tickets=len(sent),
        recorded_tickets=len(sent & seen),
        without_attempt=sorted(sent - seen),
        never_closed=sorted(sent - ids("ticket_closed")),
    )
