"""Check CITATION.cff against the CFF schema and the package version."""
import argparse
import hashlib
import json
import tomllib
from pathlib import Path

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--schema', type=Path, required=True, help='Downloaded CFF 1.2.0 schema.json')
    args = parser.parse_args()
    raw = args.schema.read_bytes()
    schema = json.loads(raw)
    if schema.get('$id') != 'https://citation-file-format.github.io/1.2.0/schema.json':
        raise ValueError('Expected CFF 1.2.0 schema')
    cff = (ROOT / 'CITATION.cff').read_bytes()
    citation = yaml.safe_load(cff)
    jsonschema.Draft7Validator.check_schema(schema)
    jsonschema.Draft7Validator(schema, format_checker=jsonschema.FormatChecker()).validate(citation)
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    draft = json.loads((ROOT / 'release/metadata-draft.json').read_text())
    if citation['version'] != project['version'] or draft['software_version'] != project['version']:
        raise ValueError('Citation/package/draft version mismatch')
    if citation['title'] != draft['title']:
        raise ValueError('Citation/archive title mismatch')
    print(json.dumps(dict(status='PASS', cff_version=citation['cff-version'], software_version=citation['version'],
                          citation_sha256=hashlib.sha256(cff).hexdigest(),
                          schema_sha256=hashlib.sha256(raw).hexdigest(),
                          scope='Schema and version/title consistency, not author/DOI authenticity'), indent=2))


if __name__ == '__main__':
    main()
