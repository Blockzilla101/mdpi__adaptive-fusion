FROM mariadb:latest

RUN apt-get update && \
    apt-get install -y --no-install-recommends mariadb-plugin-rocksdb && \
    rm -rf /var/lib/apt/lists/*

