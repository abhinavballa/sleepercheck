# The scan machine: kernel, initrd and root disk for vm.py. Run it with: python -m sleepercheck.vm image
# Pinned: the base image by digest, Debian packages by snapshot date, Python packages by hash.
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS base
ENV DEBIAN_FRONTEND=noninteractive PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN set -eu; S=20261228T000000Z; K=/usr/share/keyrings/debian-archive-keyring.gpg; rm -rf /etc/apt/sources.list /etc/apt/sources.list.d/*; \
    { echo "deb [check-valid-until=no signed-by=$K] https://snapshot.debian.org/archive/debian/$S bookworm main"; \
      echo "deb [check-valid-until=no signed-by=$K] https://snapshot.debian.org/archive/debian-security/$S bookworm-security main"; } > /etc/apt/sources.list; \
    apt-get -o Acquire::Retries=5 update

# Debian's cloud kernel has virtio as modules, so its initrd has to load them. The console is one of those, so the initrd starts without
# any open file descriptors, and udev breaks: conf.d gives it some (read by /init, which is process 1, and by the tool that builds the initrd).
FROM base AS kernel
RUN set -eu; apt-get install -y --no-install-recommends linux-image-cloud-arm64 initramfs-tools udev e2fsprogs; \
    for o in PCI_HOST_GENERIC VIRTIO_PCI VIRTIO_BLK VIRTIO_CONSOLE HW_RANDOM_VIRTIO EXT4_FS; do grep -Eq "^CONFIG_$o=[ym]" /boot/config-* || { echo "the kernel lacks $o"; exit 1; }; done; \
    printf '%s\n' virtio_pci virtio_blk virtio_console virtio_rng ext4 >> /etc/initramfs-tools/modules; \
    echo 'if [ $$ = 1 ]; then exec </dev/null >/dev/kmsg 2>&1; fi' > /etc/initramfs-tools/conf.d/console; \
    V=$(ls /lib/modules); mkdir /out; rm -f "/boot/initrd.img-$V"; update-initramfs -c -k "$V"; cp "/boot/initrd.img-$V" /out/initrd; \
    gzip -dc "/boot/vmlinuz-$V" > /out/vmlinuz 2>/dev/null || cp "/boot/vmlinuz-$V" /out/vmlinuz

# Everything is fetched first, checked by hash; the compile itself has no network, so it can't pull in anything else.
# Compiled for every Apple Silicon Mac (M1 and later), not just for the one that builds it.
FROM base AS llama
RUN apt-get install -y --no-install-recommends build-essential cmake ninja-build
COPY requirements.txt /
RUN set -eu; sed -n '/^# only used/,$p' /requirements.txt > /tools.txt; sed '/^# only used/,$d' /requirements.txt > /guest.txt; \
    pip install --no-deps --only-binary :all: --require-hashes -r /tools.txt; \
    pip download --no-deps --no-build-isolation --require-hashes -r /guest.txt -d /wheels
RUN --network=none CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DLLAVA_BUILD=OFF" \
    pip install --no-deps --no-build-isolation --no-index --find-links /wheels --require-hashes -r /guest.txt --target /py

FROM base AS guest
RUN apt-get install -y --no-install-recommends e2fsprogs libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=llama /py/ /usr/local/lib/python3.12/site-packages/
COPY sleepercheck/ /usr/local/lib/python3.12/site-packages/sleepercheck/
COPY init.py /sbin/scan-init
RUN set -eu; mkdir -p /model /scratch; chmod -R a+rX /usr/local/lib/python3.12/site-packages; chmod 755 /sbin/scan-init; \
    python3 -m compileall -q /usr/local/lib/python3.12/site-packages; python3 -I -c "import llama_cpp, sleepercheck.vm"

FROM kernel AS pack
COPY --from=guest / /tree/
RUN set -eu; mkdir -p /tree/proc /tree/sys /tree/dev /tree/run /tree/tmp; \
    mke2fs -q -t ext4 -O ^has_journal -m 0 -d /tree /out/root.img "$(( $(du -sm /tree | cut -f1) * 5 / 4 + 64 ))M"

FROM scratch
COPY --from=pack /out/ /
