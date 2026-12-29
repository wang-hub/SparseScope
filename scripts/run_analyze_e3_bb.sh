#!/bin/bash
set -u
docker cp /tmp/analyze_e3_endpoint.py mindie:/root/p3_src/analyze_e3_endpoint.py
docker exec mindie bash -lc 'cd /root/p3_src && python3 analyze_e3_endpoint.py'
