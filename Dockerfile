# syntax=docker/dockerfile:1
ARG DEAL_II_IMAGE=dealii/dealii:v9.7.1-noble@sha256:28a40c95e76879c717a96ea3f5c87cc00ec1d7a4ce9d250ab936fb723eab6995
FROM ${DEAL_II_IMAGE} AS build
USER root
WORKDIR /src
COPY CMakeLists.txt nonlinear-poro-viscoelasticity.cc ./
COPY docker/ docker/
ARG BUILD_JOBS=2
ENV CCACHE_DIR=/var/cache/ccache CCACHE_BASEDIR=/src CCACHE_NOHASHDIR=true
RUN if ! command -v ccache >/dev/null; then \
      apt-get update && apt-get install -y --no-install-recommends ccache \
      && rm -rf /var/lib/apt/lists/*; \
    fi
RUN --mount=type=cache,target=/var/cache/ccache \
    set -eu; \
    for config in Debug Release; do \
      build_dir="/build/$config"; \
      cmake -S . -B "$build_dir" -GNinja \
        -DCMAKE_BUILD_TYPE="$config" -DCMAKE_INSTALL_PREFIX=/opt/exabrain \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DEXABRAIN_NATIVE_ARCH=OFF \
        -DCMAKE_CXX_FLAGS="-ffile-prefix-map=/src=/exabrain/source -ffile-prefix-map=$build_dir=/exabrain/build"; \
      cmake --build "$build_dir" -j "$BUILD_JOBS"; \
      cmake --install "$build_dir"; \
    done

# Match the deal.II SDK and shared-library ABI used by the other components.
FROM ${DEAL_II_IMAGE}
USER root
COPY --from=build /opt/exabrain /opt/exabrain
COPY --from=build /usr/share/common-licenses/GPL-3 /opt/exabrain/share/exabrain/COPYING
ARG VCS_REF=unknown
ARG VERSION=development
ARG SOURCE_URL=https://github.com/BRAINIACS-Group/ExaBrain
LABEL org.opencontainers.image.title="ExaBrain" \
      org.opencontainers.image.source="${SOURCE_URL}" \
      org.opencontainers.image.licenses="GPL-3.0-or-later" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}"
ENV PATH="/opt/exabrain/bin:${PATH}" \
    CMAKE_PREFIX_PATH="/opt/exabrain" \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1
RUN install -d -m 1777 /work
WORKDIR /work
USER 1000:1000
ENTRYPOINT ["/opt/exabrain/bin/nonlinear-poro-viscoelasticity"]
