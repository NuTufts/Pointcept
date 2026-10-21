#!/bin/bash

export PYTHONPATH=$PWD:$PYTHONPATH
# pysbn-detinfo / pysbn-flashmodel (wrapped by lartpc/detinfo and lartpc/flashmatch/model)
source "$(dirname "${BASH_SOURCE[0]}")/scripts/pysbn_env.sh"
