
## Container image

ExaBrain uses the same deal.II 9.7.1 SDK and library ABI as the MetricFlowX
and dealiix-platform images. The container installs both configurations in one
prefix.

| Configuration | Installed executable |
| --- | --- |
| Release | `/opt/exabrain/bin/nonlinear-poro-viscoelasticity` |
| Debug | `/opt/exabrain/bin/nonlinear-poro-viscoelasticity_debug` |

The container starts the Release executable as UID/GID 1000 in `/work`.
This version of ExaBrain reads `parameters.prm` from its working directory
and writes output there. Mount a writable case directory at `/work`.

```sh
docker build -t exabrain:local .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" exabrain:local
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" \
  --entrypoint /opt/exabrain/bin/nonlinear-poro-viscoelasticity_debug exabrain:local
```

The installed smoke test uses a bundled parameter file. It runs in
a temporary directory and checks that the first nonlinear step converges.

```sh
for config in Release Debug; do
  docker run --rm --entrypoint /opt/exabrain/share/exabrain/smoke-test.sh \
    exabrain:local "$config"
done
```

The GitHub Actions container workflow builds and tests native `linux/amd64`
and `linux/arm64` images. The canonical publication is
`ghcr.io/brainiacs-group/exabrain`. The development tag tracks the tested
default branch and the `sha-<commit>` tag identifies a tested source
revision. Stable Git tags of the form `vX.Y.Z` publish a matching image tag.
Consumers can pin the multi-platform image digest. For development builds,
the workflow identifies equivalent container inputs so a matching image can
be reused.
