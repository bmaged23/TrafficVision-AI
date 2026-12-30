# V5 release checklist

[GitHub releases](https://github.com/bmaged23/TrafficVision-AI/releases) · [GitHub Packages](https://github.com/bmaged23/TrafficVision-AI/pkgs/container/trafficvision-ai) · [Docker Hub](https://hub.docker.com/r/bmaged23/trafficvision/tags)

The tag workflow tests the checkout, then builds one versioned image for both registries. The GitHub package uses the workflow token and the Docker Hub mirror uses a separate repository secret. A release tag leaves the existing `v5` alias unchanged.

```bash
docker pull ghcr.io/bmaged23/trafficvision-ai:v5.0.2
docker pull bmaged23/trafficvision:v5.0.2
```

The [manifest](v5-manifest.json) is the source of truth for V5. It pins the inference code, runtime settings and seven local asset files. The two evaluation CSV hashes are optional for inference. API and documentation changes do not change the frozen decision policy.

## Verify the checkout

Use Python 3.11 or later for the artifact tool and the project inference environment for the tests.

```bash
python3 tools/publishing/v5_artifacts.py verify
python3 tools/publishing/v5_artifacts.py verify --with-evidence
.venv-local-gpu/bin/python -m unittest discover -s tests
```

For a private transfer, choose a new directory outside the checkout. The bundle preserves relative paths and includes a manifest and a model release index.

```bash
python3 tools/publishing/v5_artifacts.py stage --output ../trafficvision-v5-private
python3 tools/publishing/v5_artifacts.py restore --source ../trafficvision-v5-private
```

Restore checks against the checkout manifest and refuses to replace mismatched files. Only load trusted checkpoints. An integrity hash does not make an arbitrary pickle safe.

## Public release

- Keep the existing research repository private until its history is reviewed. Removing binaries from the index does not erase historical commits. Use a fresh source export for a public repository.
- Review training licenses and attribution for each model, including downstream distribution of Ultralytics weights. Inspect detector training metadata for local paths and run identifiers. Export minimized candidates separately and compare decisions on held-out clips before assigning a new manifest.
- Check the [published model cards](huggingface/README.md). Publish only cleared files under the intended Hugging Face account. Record the full revision and check a fresh restore using `restore --repo-id OWNER/REPO --revision COMMIT_SHA` with huggingface_hub installed. This requires an exact match to the selected manifest.
- Build the [image](../docs/docker/README.md) from verified assets. Run a GPU smoke test with networking disabled. Inspect the video and CSV, then record the image digest. The image embeds the same weights and needs the same redistribution review.
- Use [docker/README.md](../docker/README.md) as the Docker Hub overview. Its absolute image links require a public GitHub branch. Link the public AVIF directly and label the access-controlled Kaggle source separately.
- Review the [demo cut](../docs/demo/README.md) for identifying information and footage rights. Do not publish private evaluation evidence or plate logs.
- Verify all public links from a signed-out browser before tagging. No container, tag or Hub upload is implied by this checklist.

## Source export

Run `python3 tools/publishing/export_source.py` from the research checkout to create `dist/trafficvision-v5/`. It requires an unused destination. Inspect the result for permissions and sensitive content before making it public. Private datasets, experiment archives and Git history stay in the research checkout.
