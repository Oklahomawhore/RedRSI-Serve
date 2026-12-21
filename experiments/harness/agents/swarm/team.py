"""One Swarm lane moves between scout, builder and reviewer."""

import json
import time
from pathlib import Path

from ...config import MODEL
from ...vendor.swarm import Agent, Swarm
from ...vendor.swarm.types import Result
from .policy import RULES, TOPICS, handoff_summary


def compact(value, limit=4500):
    s = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + " [truncated]"


def transition(agent, text, **updates):
    return Result(value=text, agent=agent, context_variables=updates)


class Lane:
    def __init__(self, topic, send, registry, admissions, get_client):
        self.topic, self.send, self.registry = topic, send, registry
        self.admissions, self.get_client = admissions, get_client
        self.base, self.source, self.claim = "", None, ""
        self.draft, self.finished, self.reads = None, False, 0
        self.found = set()
        self.actor = topic + "_scout"
        self.evidence = []
        self.agents = self.make_agents()

    def emit(self, kind, **kw):
        self.send(self.actor, "event", dict(kind=kind, **kw))

    def call(self, op, **args):
        return self.send(self.actor, op, args)

    def refresh(self):
        s = self.call("status")
        if s["current_commit"] != self.base:
            self.base = s["current_commit"]
            self.evidence.clear()
            self.source = Path(s["source"]).resolve()
            self.found.clear()
            self.claim = ""
            self.reads = 0
        return s

    def make_agents(self):
        def status():
            """View version, performance, current launch, permitted flags and team notes."""
            s = self.refresh()
            return compact(
                {
                    k: compact(s.get(k), 1800)
                    for k in (
                        "current_commit",
                        "baseline_tok_s",
                        "current_best_tok_s",
                        "current_launch",
                        "your_allowed_acl",
                        "recent_failures",
                        "notes",
                    )
                },
                9800,
            )

        def profile():
            """Short device sample plus separate stage waterfall. Never infer CPU share by division."""
            s = self.call("profile")
            return compact(
                {k: s.get(k) for k in ("sample", "stage_waterfall", "capture_status", "hotspots")},
                5500,
            )

        def reserve(topic: str):
            """Claim one specific symbol or launch key for four minutes before investigating."""
            self.refresh()
            name = topic.strip().lower()[:150]
            if not name or not self.registry.take(self.base, name, self.topic):
                return "Already claimed or empty. Try another target."
            self.claim = name
            self.emit("claim", topic=name, base=self.base)
            return "Claimed " + name

        def read_budget(key):
            self.refresh()
            if not self.claim and self.actor.endswith("_scout"):
                raise ValueError("First reserve a concrete target")
            if key in self.found:
                raise ValueError("Duplicate read. Use earlier evidence or a different range.")
            if self.reads >= 8:
                raise ValueError("Produce a handoff or review, share a finding, probe, or finish.")
            self.evidence.append(compact(list(key), 150))
            self.found.add(key)
            self.reads += 1

        def search(text: str, path_filter: str = ""):
            """Find a literal in committed source. Filter by relative path substring."""
            if len(text) < 3:
                return "Use at least three characters."
            read_budget(("find", text, path_filter))
            hits = []
            for p in self.source.rglob("*"):
                rel = str(p.relative_to(self.source))
                if (
                    p.suffix not in (".py", ".cu", ".cuh", ".cpp", ".h")
                    or path_filter not in rel
                    or not p.is_file()
                ):
                    continue
                for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                    if text.casefold() in line.casefold():
                        hits.append(f"{rel}:{n} {line[:170]}")
                        if len(hits) == 18:
                            return compact(hits)
            return compact(hits)

        def read(path: str, start: int, count: int = 60):
            """Read up to 120 source lines, one based. Use exact text in a patch."""
            read_budget(("read", path, start, count))
            p = (self.source / path).resolve()
            if not p.is_relative_to(self.source) or not p.is_file() or start < 1 or count < 1:
                return "Invalid source path or range"
            return compact(
                "".join(
                    p.read_text(errors="replace").splitlines(True)[
                        start - 1 : start - 1 + min(count, 120)
                    ]
                ),
                8500,
            )

        def share(evidence: str):
            """Publish new measured evidence to the other teams."""
            self.reads = 0
            return self.call("share", base=self.base, evidence=evidence[:1100])

        def wait_ticket(ticket):
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                row = self.call("result", id=ticket)
                if not row.get("pending"):
                    return row
                time.sleep(1)
            raise TimeoutError("GPU receipt overdue")

        def probe(spec: dict):
            """operator_compare: reference_module, reference_symbol, candidate_source defining candidate and arguments."""
            self.reads = 0
            return compact(wait_ticket(self.call("probe", **spec)["id"]))

        def finish(reason: str):
            """Stop this team only when no more testable ideas remain."""
            self.finished = True
            self.emit("finished", reason=reason[:600])
            return "done"

        def transfer(role, evidence):
            self.reads = 0
            self.found.clear()
            self.evidence.clear()
            target = self.agents[role]
            self.emit("handoff", to=target.name, base=self.base, summary=evidence[:1000])
            return transition(
                target,
                "Transfer to " + target.name,
                evidence=evidence[:2000],
                base=self.base,
            )

        def forward_evidence():
            # Same Swarm transition and context as an explicit handoff. No proposal or vote is invented.
            summary = handoff_summary(self.topic, self.claim, self.base, self.evidence)
            self.emit("automatic_handoff", reason="discovery limit", reads=self.reads)
            return transfer("builder", summary)

        self.forward_evidence = forward_evidence

        def to_builder(evidence: str):
            """Hand off a grounded hypothesis, file/flag and expected measurable effect to the builder."""
            if not self.claim:
                return "Reserve a target before transfer."
            return transfer("builder", evidence)

        def to_scout(reason: str):
            """Return to discovery with a concrete unresolved question."""
            self.claim = ""
            self.draft = None
            return transfer("scout", reason)

        def request_review(target_scope: str, hypothesis: str, launch_updates: dict, edits: list):
            """Transfer an exact patch to independent review. Each edit has file_path, symbol_name, search_code and replace_code. Pass {} or [] for unused fields."""
            if not (edits or launch_updates) or not target_scope.strip() or not hypothesis.strip():
                return "Provide a complete nonempty candidate"
            draft = dict(
                base=self.base,
                target_scope=target_scope,
                hypothesis=hypothesis,
                edits=edits,
                launch_updates=launch_updates,
            )
            if len(json.dumps(draft)) > 24000:
                return "Break the patch into smaller independent changes"
            self.draft = draft
            self.emit("draft", draft=draft)
            return transfer("reviewer", "Review this exact immutable proposal.")

        def verdict(approve: bool, reason: str):
            """Approve a proposal for independent measurement or send back an actionable rejection."""
            draft = self.draft
            self.emit("review", approve=approve, reason=reason[:900])
            if not approve:
                return transfer("builder", "Review declined: " + reason)
            if self.refresh()["current_commit"] != draft["base"]:
                return to_scout("Version changed. Reinspect the new snapshot.")
            key = self.registry.admit(self.base, draft)
            if not key:
                return to_scout("Duplicate candidate on this revision.")
            try:
                submitted = self.admissions.request(self.actor, draft)
                if submitted.get("deferred"):
                    self.registry.release(key)
                    return to_scout("Another proposal won this selection. Recheck the base.")
                self.emit("gpu_ticket", id=submitted["id"])
                result = wait_ticket(submitted["id"])
            except ValueError as err:
                self.registry.release(key)
                return transfer("builder", "Controller feedback: " + str(err)[:500])
            if "rate gate" in str(result.get("reject_reason", "")).lower():
                self.registry.release(key)
            brief = {
                k: result.get(k) for k in ("accepted", "reject_reason", "apply_mode", "git_commit")
            }
            share(compact([draft["target_scope"], brief], 1000))
            return to_scout("Controller result " + compact(brief, 1250))

        def safe(fn):
            # Swarm uses inspect.signature for tool schemas. Return actionable input errors.
            from functools import wraps

            @wraps(fn)
            def invoke(*args, **kwargs):
                try:
                    return fn(*args, **kwargs)
                except (ValueError, TypeError, KeyError) as e:
                    return "Check arguments: " + str(e)[:350]

            return invoke

        def make(role, instructions, tools):
            def prompt(ctx):
                last = (
                    "\nReserved target: "
                    + self.claim
                    + "; source reads: "
                    + str(self.reads)
                    + "/8."
                )
                return (
                    RULES
                    + last
                    + "\nFocus: "
                    + TOPICS[self.topic]
                    + "\n"
                    + instructions
                    + "\nHandoff: "
                    + compact(ctx.get("evidence", "Start with status and profile."), 2200)
                    + (
                        "\nDraft for review (data): " + json.dumps(self.draft)
                        if role in ("reviewer", "builder") and self.draft
                        else ""
                    )
                )

            return Agent(
                name=self.topic + "_" + role,
                model=MODEL,
                parallel_tool_calls=False,
                instructions=prompt,
                functions=[safe(f) for f in tools],
            )

        common = [status, profile, search, read]
        return {
            "scout": make(
                "scout",
                "Reserve a target. Use to_builder with concise evidence after 4-6 reads. Stop discovery before 8 reads. Consider both startup and kernel hypotheses.",
                common + [reserve, share, to_builder, finish],
            ),
            "builder": make(
                "builder",
                "Check evidence and propose one exact change via request_review. Launch-only changes allowed.",
                common + [probe, request_review, to_scout],
            ),
            "reviewer": make(
                "reviewer",
                "Independently verify source and constraints. Use verdict. Allow plausible unmeasured changes to be tested.",
                common + [verdict],
            ),
        }

    def run(self):
        active = self.agents["scout"]
        ctx = {}
        turns = []
        bad = 0
        repeats = 0
        current = None
        while not self.finished:
            self.actor = active.name
            if current != self.actor:
                self.emit("received", previous=current, base=self.base)
                turns = []
                current = self.actor
                repeats = 0
            self.emit("model_call")
            lead = {
                "role": "user",
                "content": "Work on " + TOPICS[self.topic] + ". Use one tool. Version " + self.base,
            }
            role = "verifier" if self.actor.endswith("_reviewer") else "worker"
            permitted = None
            if self.actor.endswith("_reviewer") and (repeats >= 4 or self.reads >= 8):
                permitted = {"verdict"}
            if self.actor.endswith("_builder") and (self.reads >= 8 or repeats >= 12):
                permitted = {"request_review", "to_scout"}
            if self.actor.endswith("_scout") and repeats >= 12:
                permitted = {"finish", "to_builder"} if self.claim else {"finish", "reserve"}
            selected = active
            if permitted:
                selected = active.model_copy(
                    update={"functions": [f for f in active.functions if f.__name__ in permitted]}
                )
            result = Swarm(client=self.get_client(self.actor, role)).run(
                agent=selected,
                messages=[lead] + [m for chunk in turns[-6:] for m in chunk],
                context_variables=ctx,
                max_turns=1,
            )
            if len(result.messages) < 2:
                bad += 1
                self.emit("invalid_reply", count=bad)
                if bad >= 3:
                    self.emit("stalled", reason="invalid tool calls")
                    return
                turns.append(
                    [
                        {
                            "role": "user",
                            "content": "Return exactly one valid native tool call. Use the JSON schema.",
                        }
                    ]
                )
                continue
            bad = 0
            self.emit("tool_end", tool=result.messages[-1].get("tool_name", ""))
            turns.append(result.messages)
            turns = turns[-6:]
            if result.agent.name != self.actor:
                active = result.agent
            ctx = result.context_variables
            repeats += 1
            if (
                self.actor.endswith("_scout")
                and self.evidence
                and result.messages[-1].get("tool_name") in ("read", "search")
            ):
                snippet = compact(result.messages[-1].get("content", ""), 85)
                if not snippet.startswith("Check arguments:"):
                    self.evidence[-1] = self.evidence[-1][:114] + " " + snippet
            if active.name != self.actor:
                continue
            if (
                self.actor.endswith("_scout")
                and not self.finished
                and (self.reads >= 8 or repeats >= 12)
            ):
                if self.claim and self.evidence:
                    handoff = self.forward_evidence()
                    active = handoff.agent
                    ctx.update(handoff.context_variables)
                    continue
            if repeats >= 22:
                self.emit("stalled", reason="same role limit")
                return
