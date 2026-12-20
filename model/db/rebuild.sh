#!/usr/bin/bash

docker build -t mariadb-rocksdb .
docker compose up -d --force-recreate
