"""Check the SVFAP files and describe them in assets.json."""
import argparse
import json
from pathlib import Path
from adapter import EXPECTED_ASSETS, verify_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--implementation', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    paths = verify_assets(dict(svfap_adapter=args.implementation, svfap_source=args.source,
                               svfap_encoder=args.encoder))
    value = {key: dict(path=path, sha256=EXPECTED_ASSETS[key]) for key, path in paths.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(status='assets_verified', output=str(args.output), model_imported=False,
                          permission_or_license_clearance=False)))


if __name__ == '__main__':
    main()
