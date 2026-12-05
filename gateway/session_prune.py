"""``session.prune``: the owner runs `hermes sessions prune` for its own store.

The CLI computes the filters and shows the preview from a read-only view; the delete itself is
this owner's write, through the same ``prune_sessions`` / ``retire_prunable`` path housekeeping
uses (busy sessions and the logical owner of a retained reset child are skipped). A CLI writing
the store under a live gateway would be a second writer, so it never does.

A standalone dashboard's bulk delete (``ids``) and delete-empty sweep (``empty``) come here for the
same reason: the owner runs the store calls those routes run when no gateway owns the home.
"""
import asyncio
from pathlib import Path

from persistence.core.errors import AuthorityRefusal

_SCALARS = (type(None), bool, int, float, str)


def _forwarded_login_subject(actor) -> str | None:
    """A structured ``auth:v1:`` dashboard login a maintenance ticket forwarded, else None.

    The native CLI/housekeeping operator's ticket carries the host owner subject (not a structured
    login), so it keeps store-wide reach. A forwarded dashboard login is namespaced as
    ``auth:v1:[provider, issuer, user]`` and must be scoped to the rows that login's single-row
    delete could remove — the same boundary ``session.mutate`` already enforces.
    """
    subject = getattr(actor, "subject", None)
    if not isinstance(subject, str):
        return None
    from gateway.session_identity import parse_authenticated_subject
    return subject if parse_authenticated_subject(subject) is not None else None


def _rows_actor_may_delete(store, profile_id: str, subject: str, session_ids) -> tuple[list, list]:
    """Partition *session_ids* into the rows *subject* may delete and the foreign rows it may not.

    A no-claim read through the same ``authorize_history`` rule the single-row mutation uses:
    ``True`` admits, a refusal/``False`` keeps the row. Nothing foreign is silently deleted; the
    caller reports the skipped ids back to the UI.
    """
    from gateway.session_persistence import owner_rule
    rule = owner_rule()
    allowed: list = []
    skipped: list = []
    for session_id in dict.fromkeys(session_ids):  # de-duplicate while preserving order
        try:
            admitted = store.bindings.authorize_history(
                session_id=session_id, profile_id=profile_id, subject=subject,
                may_create=False, native_transport=False, owner=rule)
        except AuthorityRefusal:
            admitted = False
        (allowed if admitted else skipped).append(session_id)
    return allowed, skipped


def _filters(raw):
    from persistence.housekeeping.maintenance import PRUNE_FILTER_NAMES
    if (not isinstance(raw, dict) or set(raw) - (PRUNE_FILTER_NAMES | {'older_than_days'})
            or not all(isinstance(value, _SCALARS) for value in raw.values())):
        raise AuthorityRefusal('invalid_params')
    return dict(raw)


async def prune(connection, ref, params):
    authority, actor = connection.authority, connection.actor
    # Store-wide deletion across every principal's rows: the local operator only (a ticket from
    # this host's private control socket), never a remote or browser grant.
    if not connection.native_owner or 'session:operator' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    if actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    # A forwarded dashboard login still arrives over the native socket, but its structured subject
    # names a specific login: scope the deletion to that login's rows rather than the whole store.
    login_subject = _forwarded_login_subject(actor)
    never_active, ids = params.get('never_active_days'), params.get('ids')
    modes = ('filters' in params, never_active is not None, ids is not None, params.get('empty') is True)
    if sum(modes) != 1 or (
            never_active is not None and (isinstance(never_active, bool) or not isinstance(never_active, (int, float))
                                          or never_active < 0)) or (
            ids is not None and (not isinstance(ids, list) or len(ids) > 500
                                 or not all(isinstance(sid, str) and sid for sid in ids))):
        raise AuthorityRefusal('invalid_params')
    filters = _filters(params['filters']) if 'filters' in params else None
    authority._require_admission_open()
    from gateway.session_runtime_workers import track_mutation
    task = track_mutation(authority, _apply(authority, filters, never_active, ids, modes[3], login_subject))
    return await asyncio.shield(task)


async def _apply(authority, filters, never_active, ids=None, empty=False, login_subject=None):
    from hermes_constants import get_hermes_home
    from gateway.session_ingress_media import native_inputs_root
    from gateway.session_mutations import retire_live_sessions
    from gateway.session_persistence import authority_persistence
    from persistence.housekeeping.maintenance import PruneCriteria
    from session_retention import after_sessions_removed
    store = authority_persistence(authority)
    # Same transcript dir the CLI's local prune unlinks under (dispatch runs in the owner's scope).
    sessions_dir = Path(get_hermes_home()) / 'sessions'
    media_root = str(native_inputs_root())

    def scope_to_login(candidate_ids):
        """For a forwarded dashboard login, drop rows that login's single-row delete could not remove.
        The native operator (login_subject is None) keeps every candidate and full store-wide reach."""
        if login_subject is None:
            return list(candidate_ids), []
        return _rows_actor_may_delete(store, authority.profile_id, login_subject, candidate_ids)

    def prune_never_active():
        outcome = store.routing.prune_never_active(older_than_days=float(never_active), media_root=media_root)
        if outcome.deleted_ids or outcome.sessions_skipped:  # the delete ran: its post-commit work follows
            single = len(outcome.deleted_ids) == 1 and not outcome.sessions_skipped
            after_sessions_removed(store, store.scope.profile_dir, outcome.removed_ids, reason='delete',
                                   primary=outcome.deleted_ids[0] if single else None, sessions_dir=sessions_dir)
            store.routing.sweep_routing_entries_for_sessions(outcome.deleted_ids)
        return outcome

    def prune_sessions():
        bounds = {key: filters[key] for key in ('older_than_days', 'source') if key in filters}
        criteria = PruneCriteria(**{key: value for key, value in filters.items() if key not in bounds})
        def _run_cleanup(ids):
            try:
                after_sessions_removed(store, store.scope.profile_dir, ids, reason='prune',
                                       sessions_dir=sessions_dir)
            except Exception as cleanup_exc:
                cleanup_exc.__dict__['committed_ids'] = ids
                raise

        try:
            outcome = store.maintenance.prune_sessions(
                **bounds, criteria=criteria, exclude_active_write_guards=True, media_root=media_root)
        except Exception as exc:
            if committed := getattr(exc, 'committed_ids', None):
                _run_cleanup(committed)
            raise
        _run_cleanup(outcome.deleted_ids)
        return outcome

    def delete_named(named_ids):  # the dashboard's bulk delete (``hermes_cli/web_routers/sessions.py``)
        outcome = store.sessions.delete_many(named_ids, skip_guarded=True, include_compression_chain=True,
                                             media_root=media_root)
        unique = list(dict.fromkeys(named_ids))
        after_sessions_removed(store, store.scope.profile_dir, outcome.removed_ids, reason='delete',
                               primary=unique[0] if len(unique) == 1 else None)
        return outcome

    def delete_empty():  # the dashboard's delete-empty sweep
        removed = store.sessions.delete_empty(media_root=media_root)
        after_sessions_removed(store, store.scope.profile_dir, removed, reason='empty_sweep',
                               sessions_dir=sessions_dir)
        return removed

    if ids is not None:
        allowed, foreign = scope_to_login(ids)
        outcome = await asyncio.to_thread(delete_named, allowed) if allowed else None
        removed_ids = list(outcome.removed_ids) if outcome is not None else []
        guarded = list(outcome.skipped_guarded) if outcome is not None else []
        retire_live_sessions(authority, removed_ids)
        # Foreign rows are never deleted and are reported alongside any busy-guard skips so the UI
        # can keep them listed instead of implying the whole selection succeeded.
        return {'deleted': outcome.deleted if outcome is not None else 0,
                'skipped_ids': list(dict.fromkeys(guarded + foreign))}
    if empty:
        if login_subject is None:
            # Native operator: the store-wide sweep, exactly as before.
            removed = await asyncio.to_thread(delete_empty)
            retire_live_sessions(authority, list(removed))
            return {'deleted': len(removed)}
        # Forwarded login: enumerate exactly the rows ``delete_empty`` would select (same predicate
        # and idle/whole-lineage fence), keep only rows this login may delete, then remove just
        # those — never sweep another login's empties.
        def empty_candidates():
            return list(store.sessions.list_empty_ids(media_root=media_root))
        candidates = await asyncio.to_thread(empty_candidates)
        allowed, foreign = scope_to_login(candidates)
        outcome = await asyncio.to_thread(delete_named, allowed) if allowed else None
        removed = list(outcome.removed_ids) if outcome is not None else []
        retire_live_sessions(authority, removed)
        return {'deleted': len(removed), 'skipped_ids': list(dict.fromkeys(foreign))}
    if filters is None:
        if login_subject is None:
            outcome = await asyncio.to_thread(prune_never_active)
            result = {'deleted': outcome.sessions_deleted, 'routing_deleted': outcome.routing_entries_deleted,
                      'skipped': outcome.sessions_skipped}
            retire_live_sessions(authority, list(outcome.deleted_ids))
            return result
        # Forwarded login: the never-active selector only matches keyed (routed) gateway rows, whose
        # ownership is the route principal rather than a history binding; a dashboard login has no
        # route claim, so fail closed and delete nothing rather than touch another principal's rows.
        return {'deleted': 0, 'routing_deleted': 0, 'skipped': 0,
                'skipped_ids': []}
    if login_subject is None:
        try:
            outcome = await asyncio.to_thread(prune_sessions)
        except Exception as exc:
            committed = getattr(exc, 'committed_ids', None)
            if committed:
                retire_live_sessions(authority, list(committed))
            raise
        retire_live_sessions(authority, list(outcome.deleted_ids))
        return {'deleted': outcome.count}
    # Forwarded login: resolve the same whole-lineage selection the prune would delete, keep only the
    # rows this login's single-row delete could remove, and delete exactly that set.
    bounds = {key: filters[key] for key in ('older_than_days', 'source') if key in filters}
    criteria = PruneCriteria(**{key: value for key, value in filters.items() if key not in bounds})

    def selected():
        return [candidate.session_id for candidate in store.maintenance.list_prune_candidates(
            bounds.get('older_than_days'), bounds.get('source'), criteria=criteria, whole_lineages=True)]
    candidates = await asyncio.to_thread(selected)
    allowed, foreign = scope_to_login(candidates)
    outcome = await asyncio.to_thread(delete_named, allowed) if allowed else None
    removed = list(outcome.removed_ids) if outcome is not None else []
    retire_live_sessions(authority, removed)
    return {'deleted': len(removed), 'skipped_ids': list(dict.fromkeys(foreign))}
