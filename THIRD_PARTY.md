# Third-party code

The original code of FERrep is MIT licensed, Copyright (c) 2026 Michał Wróbel. This license does not cover
datasets, weights, separately installed packages or files supplied by the user.

| Component | Origin |
|---|---|
| Face alignment and the FAN adapter | [Emotion-FAN](https://github.com/Open-Debin/Emotion-FAN) revision `874e871999a2002cd5dd9dffff2c4400c2e1805b`, MIT, notices in `LICENSES/Emotion-FAN.txt`, `integrations/fan/LICENSE-Emotion-FAN.txt` and `src/ferrep/notices/Emotion-FAN.txt` |
| SVFAP adapter and check | Original code, MIT. It contains no part of SVFAP |

**Not included:** the SVFAP implementation used in our research, its source ZIP, the weights and other
files of the user. `scripts/verify_tree.py` refuses them also under other names. The SVFAP adapter only
loads files given by the user, see [SVFAP](integrations/svfap/README.md) and the
[license review](docs/licensing.md). The CEFLNet implementation is not included either.

The wheel contains the license of the project and the Emotion-FAN notice. The source archive also contains
the FAN adapter with its notice and the SVFAP adapter. Optional packages are installed separately under
their own licenses.
