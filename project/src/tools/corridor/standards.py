"""Load the project registry of infrastructure standards and catalogue profiles."""
import json
from pathlib import Path


REGISTRY_PATH = Path(__file__).resolve().parents[3] / 'standards/registry.json'


def load_registry():
    registry = json.loads(REGISTRY_PATH.read_text(encoding='utf-8'))
    if registry.get('schemaVersion') != 1:
        raise ValueError(f'{REGISTRY_PATH}: unsupported registry schema')
    for profile_id, profile in registry['profiles'].items():
        if profile['source'] not in registry['sources']:
            raise ValueError(f'{profile_id}: unknown source {profile["source"]}')
        if not (profile['section'] and profile['scope'] and profile['values']):
            raise ValueError(f'{profile_id}: requires a section, a scope, and values')
        for key, (lower, upper) in profile.get('tolerances', {}).items():
            if key not in profile['values'] or not lower <= 0 <= upper:
                raise ValueError(f'{profile_id}: invalid tolerance for {key}')
    return registry


if __name__ == '__main__':
    registry = load_registry()
    print(f'{len(registry["sources"])} sources and {len(registry["profiles"])} profiles validated')
