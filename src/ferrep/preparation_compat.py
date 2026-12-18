"""Use of preparation plans created by an earlier version of FERrep."""
import copy
import hashlib
from pathlib import Path
from .storage import ContractError

LEGACY_CORE = 'd72e9c64364a0cc3a47b8dabbf81c29d0afeb0549815ffd5d5d76466c75928a1'
LEGACY_CORES = (LEGACY_CORE, '7e381b89364cff0b004b293814b5343ef115a6f5972a6b6cefa72429b9f134ec')  # 0.8.0, 0.8.1
# Sources which affect the prepared images.
PIXEL_SOURCE_HASHES = {
    'frame_backend.py': '1779c742bbecc27134ba8f7e0e606da0d5f39de7b5fc9f0708e6702122119a03',
    'native_face.py': '6484c23bea07b4f9fe0093d147c90f378177a0ebcc780af136560d7cbd925c1b',
    'dfew.py': 'b164e40fa657e9964b2ffb962e5fc5c65a05a18b978df70f44f73264045fde59',
    'media.py': '3fb95d4d19a0d26252affbd08de2739b79fe4fc10e6d4f029ebf0869cf02b02a',
    'contracts.py': '55460d64d711b8a59e5ffb906800a66fc625be0776fbe8b500d3f1d0b906ed0b',
    'sequences.py': '6d840b16a1adeff631d50a33b004014603e8b9816f462e71ec0cb027858213ad',
    'storage.py': '80de5af338bf372835a996c119f45003c56cc98340564f794c8d310637b108d5',
}


def assert_pixel_compatibility():
    folder = Path(__file__).parent
    for name, expected in PIXEL_SOURCE_HASHES.items():
        content = (folder / name).read_bytes()
        if name in ('frame_backend.py', 'dfew.py', 'media.py'):
            # The memory check does not affect the images.
            content = content.replace(b'require_preparation', b'require_local')
        if hashlib.sha256(content).hexdigest() != expected:
            raise ContractError('Legacy preparation pixel code changed: ' + name)


def plan_difference(plan, current):
    """Describe why a plan differs from the plan for the current code, tools and packages."""
    try:
        old, new = plan['pipeline'][0], current['pipeline'][0]
    except (KeyError, IndexError, TypeError):
        return 'the current plan'
    reasons = []
    if old.get('implementation_sha256') != new['implementation_sha256']:
        reasons.append('this version of FERrep')
    changed = sorted(k for k in set(old.get('artifacts', {})) | set(new['artifacts'])
                     if old.get('artifacts', {}).get(k) != new['artifacts'].get(k))
    if changed:
        reasons.append('the files ' + ', '.join(changed))
    if old.get('parameters', {}).get('dependencies') != new['parameters'].get('dependencies'):
        reasons.append('the installed packages')
    return ' and '.join(reasons) or 'the current plan'


def check_execution_plan(plan, current):
    if plan == current:
        return dict(kind='current_plan')
    if len(plan.get('pipeline', [])) != 1 or plan['pipeline'][0]['implementation_sha256'] not in LEGACY_CORES:
        raise ContractError('Expected exact current or registered compatible preparation plan implementation: '
                            f'the plan does not match {plan_difference(plan, current)}; '
                            'use the same files or create the plan again with plan-preparation')
    assert_pixel_compatibility()
    reference = plan['pipeline'][0]['implementation_sha256']
    adjusted = copy.deepcopy(current)
    adjusted['pipeline'][0]['implementation_sha256'] = reference
    if adjusted != plan:
        raise ContractError('Legacy preparation plan/tools/dependencies changed')
    return dict(kind='registered_resource_only_compatibility', reference_core_sha256=reference,
                normalized_pixel_source_hashes=PIXEL_SOURCE_HASHES)
