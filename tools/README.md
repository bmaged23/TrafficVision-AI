# Maintainer tools

Use the repository root as the working directory. Video processing lives in the [runtime package](../src/trafficvision/), separate from these release utilities.

| Task | Entry point |
| --- | --- |
| Verify or restore model files | [Asset manager](publishing/v5_artifacts.py) and [release guide](../release/README.md) |
| Prepare the detector export | [Plate release](publishing/prepare_plate_release.py) |
| Preserve a research baseline | [Freeze verifier evidence](publishing/freeze.py) |
| Export source without weights | [Source exporter](publishing/export_source.py) |
| Rebuild the README figures | [SVG generator](documentation/figures.py) |
| Assemble a video excerpt | [Demo editor](documentation/demo.py) |
| Verify local links, diagrams, cards and demo playback | [Documentation checks](documentation/check_docs.py) |

Run `make test` and `python tools/documentation/check_docs.py` before publishing. See [CI/CD](../README.md#cicd) for the version tag policy.
