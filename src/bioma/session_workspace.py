"""Read-only session projections. Never mutate or promote a run's scientific state."""
from collections import Counter
from copy import deepcopy


def workspace_projection(payloads):
    runs, artifacts = [], []
    for payload in payloads:
        rid = payload['run_id']
        state = payload.get('state') or {}
        run = {key: deepcopy(payload.get(key)) for key in
               ('run_id', 'query', 'status', 'created_at', 'events')}
        run['state'] = {key: deepcopy(state.get(key) or []) for key in
                        ('artifacts', 'evidence', 'observations')}
        # Full event payloads remain accessible in the original run endpoint.
        run['events'] = [{key: deepcopy(value) for key, value in event.items()
                          if key not in {'state', 'message', 'payload'}}
                         for event in payload.get('events', [])]
        runs.append(run)
        for item in state.get('artifacts') or []:
            artifact = deepcopy(item)
            artifact['id'] = rid + '::' + str(item['id'])
            artifact['metadata'] = {**(item.get('metadata') or {}),
                'origin_run_id': rid, 'origin_artifact_id': item['id'],
                'origin_run_status': payload.get('status')}
            artifacts.append(artifact)
    return {'runs': runs, 'artifacts': artifacts,
            'request_history': [{'run_id': p['run_id'], 'text': p['query'],
                'previous_run_id': payloads[i-1]['run_id'] if i else None,
                'relation': 'subsequent_user_turn_not_automatic_claim_replacement'}
                for i, p in enumerate(payloads)]}


def research_memory(payloads, limit=8):
    """Bounded locator index, not copied logs, file permissions or Evidence."""
    rows = []
    for p in payloads[-limit:]:
        state = p.get('state') or {}
        counts = Counter(e.get('tool') for e in p.get('events', [])
                         if e.get('stage') == 'ToolActionObserved' and e.get('tool'))
        rows.append({'run_id': p['run_id'], 'status': p.get('status'),
            'run_details_ref': '/api/runs/' + p['run_id'],
            'tool_observation_counts': dict(counts),
            'artifact_count': len(state.get('artifacts') or []),
            'artifacts': [{'id': a.get('id'), 'uri': a.get('uri'),
                'sha256': (a.get('metadata') or {}).get('sha256'),
                'delivery_review': (a.get('metadata') or {}).get('delivery_review')}
                for a in (state.get('artifacts') or [])[:12]],
            'skills_loaded': list(dict.fromkeys(str(e.get('skill')) for e in p.get('events', [])
                if e.get('type') == 'skill.loaded' and e.get('skill')))[:24],
            'failure_code': (state.get('status_reason') or {}).get('code')
                or (p.get('failure') or {}).get('code')})
    return {'authority': 'historical_locators_only_not_evidence_or_file_access',
            'total_runs': len(payloads), 'omitted_runs': max(0, len(payloads)-limit),
            'runs': rows}
