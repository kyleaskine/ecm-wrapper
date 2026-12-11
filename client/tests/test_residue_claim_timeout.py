"""The client leaves B1-based claim defaults to the server."""
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

from lib.api_client import APIClient
from lib.work_args import WorkArgs
from lib.work_modes import AdaptiveCPUMode, Stage2ConsumerMode, WorkLoopContext


@pytest.mark.parametrize('hours', [None, 48, 120])
def test_api_sends_only_explicit_claim_timeout(hours):
    response = Mock()
    response.json.return_value = {'message': 'No residues available'}
    with patch('lib.api_client.requests.get', return_value=response) as get:
        APIClient('https://example.invalid/api/v1').get_residue_work(
            'consumer', min_b1=850_000_000, claim_timeout_hours=hours,
        )
    params = get.call_args.kwargs['params']
    assert params['min_b1'] == 850_000_000
    if hours is None:
        assert 'claim_timeout_hours' not in params
    else:
        assert params['claim_timeout_hours'] == hours


@pytest.mark.parametrize('mode_type', [Stage2ConsumerMode, AdaptiveCPUMode])
def test_work_modes_do_not_override_server_default(mode_type):
    wrapper = Mock()
    # Only the binary path is read (the -param 4 capability probe; conftest
    # simulates a build without it)
    wrapper.typed_config = SimpleNamespace(
        programs=SimpleNamespace(gmp_ecm=SimpleNamespace(path="ecm")))
    wrapper._get_api_client.return_value = wrapper.api_client
    wrapper.api_client.get_residue_work.return_value = {'residue_id': 123, 'b1': 2_900_000_000}
    ctx = WorkLoopContext(
        wrapper=wrapper, client_id='consumer',
        args=WorkArgs(workers=8, max_b1=2_900_000_000),
    )
    work = mode_type(ctx).request_work()
    assert work['residue_id'] == 123
    kwargs = wrapper.api_client.get_residue_work.call_args.kwargs
    assert 'claim_timeout_hours' not in kwargs
    assert kwargs['supports_param4'] is False  # no -param 4 residues for this build


@pytest.mark.parametrize('supports', [False, True])
def test_api_sends_param4_capability_only_when_true(supports):
    """The server withholds -param 4 residues unless the client says it can
    resume them; absent means no (older clients and builds)."""
    response = Mock()
    response.json.return_value = {'message': 'No residues available'}
    with patch('lib.api_client.requests.get', return_value=response) as get:
        APIClient('https://example.invalid/api/v1').get_residue_work(
            'consumer', supports_param4=supports)
    params = get.call_args.kwargs['params']
    assert params.get('supports_param4') == ('true' if supports else None)
