"""A forwarded dashboard login's store maintenance is scoped to that login's rows.

The dashboard forwards bulk delete / delete-empty / prune to the gateway that owns the home over a
native operator ticket. The transport is native, but the ticket's structured ``auth:v1:`` subject
names a specific dashboard login, so ``session.prune`` must apply the same per-row history boundary
the single-row ``session.mutate(delete)`` already enforces: a login can never delete a row another
login owns, while the machine's own native operator keeps full store-wide reach.
"""
import json
from types import SimpleNamespace

import pytest

from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import history_binding_key, raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session

ALICE = 'auth:v1:["oidc","https://idp.example","alice"]'
BOB = 'auth:v1:["oidc","https://idp.example","bob"]'


@pytest.fixture
def authority(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    handle = open_persistence(profile_scope(home=tmp_path))
    epoch = handle.runtime.begin_epoch(instance_id='owner')
    runner = SimpleNamespace(_draining=False,
                             session_store=SimpleNamespace(retire_runtime_sessions=lambda ids: None))
    auth = SessionAuthority(runner, profile_id=str(tmp_path), instance_id='owner',
                            epoch=epoch, persistence=handle)
    for sid, subject in (('alice-row', ALICE), ('bob-row', BOB)):
        seed_session(handle, sid, 'cli')
        seed_messages(handle, sid, {'role': 'user', 'content': 'hi'})
        binding = json.dumps([str(tmp_path), subject], separators=(',', ':'))
        raw_holder(handle)._execute_write(lambda conn, b=binding, s=sid: conn.execute(
            'INSERT INTO state_meta(key,value) VALUES(?,?)', (history_binding_key(s), b)))
    with handle:
        yield SimpleNamespace(handle=handle, authority=auth, home=tmp_path)


def _native_operator(auth):
    # The native CLI / housekeeping ticket: host owner subject, native bootstrap, operator.
    identity = {'user_id': 'local-operator', 'provider': 'local', 'profile_id': auth.profile_id,
                'instance_id': auth.instance_id, 'native_bootstrap': True,
                'capabilities': ['session:create', 'session:read', 'session:submit',
                                 'session:control', 'session:operator']}
    return AuthorityConnection(auth, object(), identity, operator=True)


def _forwarded_login(auth, subject):
    # A dashboard login forwarded over the native socket: structured auth:v1 subject, native
    # bootstrap (the admission path always stamps it) with the operator capability.
    identity = {'user_id': subject, 'provider': 'local', 'profile_id': auth.profile_id,
                'instance_id': auth.instance_id, 'native_bootstrap': True,
                'capabilities': ['session:create', 'session:read', 'session:submit',
                                 'session:control', 'session:operator']}
    return AuthorityConnection(auth, object(), identity, operator=True)


async def _dispatch(conn, method, **params):
    return await conn.dispatch({'id': 1, 'method': method, 'params': params})


@pytest.mark.asyncio
async def test_native_operator_keeps_store_wide_bulk_delete(authority):
    conn = _native_operator(authority.authority)
    assert conn.native_owner is True
    frame = await _dispatch(conn, 'session.prune', ids=['alice-row', 'bob-row'])
    assert 'error' not in frame, frame
    assert frame['result']['deleted'] == 2
    assert session_row(authority.handle, 'alice-row') is None
    assert session_row(authority.handle, 'bob-row') is None


@pytest.mark.asyncio
async def test_forwarded_login_bulk_delete_keeps_the_other_logins_row(authority):
    conn = _forwarded_login(authority.authority, ALICE)
    assert conn.actor.subject == ALICE
    frame = await _dispatch(conn, 'session.prune', ids=['alice-row', 'bob-row'])
    assert 'error' not in frame, frame
    # Alice removes only her own row; Bob's row is reported as skipped and survives.
    assert frame['result']['deleted'] == 1
    assert frame['result']['skipped_ids'] == ['bob-row']
    assert session_row(authority.handle, 'alice-row') is None
    assert session_row(authority.handle, 'bob-row') is not None


@pytest.mark.asyncio
async def test_forwarded_login_single_mutate_delete_matches_the_bulk_boundary(authority):
    # The single-row verb already enforced this: the bulk path must now agree.
    conn = _forwarded_login(authority.authority, ALICE)
    frame = await _dispatch(conn, 'session.mutate', session_id='bob-row',
                            request_id='req-1', expected_revision=0,
                            operation='delete', payload={})
    assert 'error' in frame
    assert frame['error']['message'] == 'permission_denied'
    assert session_row(authority.handle, 'bob-row') is not None


@pytest.mark.asyncio
async def test_forwarded_login_delete_empty_never_sweeps_a_foreign_row(authority):
    # Make Bob's row an empty, ended row (the delete-empty selection) while Alice owns none empty.
    raw_holder(authority.handle)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET message_count=0, ended_at=? WHERE id='bob-row'", (1.0,)))
    raw_holder(authority.handle)._execute_write(lambda conn: conn.execute(
        "DELETE FROM messages WHERE session_id='bob-row'"))
    conn = _forwarded_login(authority.authority, ALICE)
    frame = await _dispatch(conn, 'session.prune', empty=True)
    assert 'error' not in frame, frame
    assert frame['result']['deleted'] == 0
    assert 'bob-row' in frame['result']['skipped_ids']
    assert session_row(authority.handle, 'bob-row') is not None
    # The native operator's sweep still clears it.
    operator = _native_operator(authority.authority)
    frame = await _dispatch(operator, 'session.prune', empty=True)
    assert 'error' not in frame and frame['result']['deleted'] == 1
    assert session_row(authority.handle, 'bob-row') is None


@pytest.mark.asyncio
async def test_forwarded_login_delete_empty_uses_the_same_selection_as_the_sweep(authority):
    # Two empty, ended rows, one per login: the scoped sweep must pick exactly the rows the native
    # delete_empty predicate selects, then keep only the calling login's.
    for sid in ('alice-row', 'bob-row'):
        raw_holder(authority.handle)._execute_write(
            lambda conn, s=sid: conn.execute(
                "UPDATE sessions SET message_count=0, ended_at=? WHERE id=?", (1.0, s)))
        raw_holder(authority.handle)._execute_write(
            lambda conn, s=sid: conn.execute(
                "DELETE FROM messages WHERE session_id=?", (s,)))
    store = authority.handle
    selected = {str(sid) for sid in store.sessions.list_empty_ids(media_root='')}
    assert selected == {'alice-row', 'bob-row'}  # identical selection to the native sweep

    conn = _forwarded_login(authority.authority, ALICE)
    frame = await _dispatch(conn, 'session.prune', empty=True)
    assert 'error' not in frame, frame
    assert frame['result']['deleted'] == 1
    assert frame['result']['skipped_ids'] == ['bob-row']
    assert session_row(authority.handle, 'alice-row') is None
    assert session_row(authority.handle, 'bob-row') is not None


@pytest.mark.asyncio
async def test_forwarded_login_filter_prune_is_scoped_to_owned_rows(authority):
    import time
    ended = time.time() - 100
    for sid in ('alice-row', 'bob-row'):
        raw_holder(authority.handle)._execute_write(
            lambda conn, s=sid: conn.execute(
                'UPDATE sessions SET ended_at=? WHERE id=?', (ended, s)))
    conn = _forwarded_login(authority.authority, ALICE)
    frame = await _dispatch(conn, 'session.prune',
                            filters={'archived': False})
    assert 'error' not in frame, frame
    assert frame['result']['deleted'] == 1
    assert frame['result']['skipped_ids'] == ['bob-row']
    assert session_row(authority.handle, 'alice-row') is None
    assert session_row(authority.handle, 'bob-row') is not None
