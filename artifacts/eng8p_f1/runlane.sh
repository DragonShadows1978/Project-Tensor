#!/bin/bash
lane=$1
T=/tmp/eng8pf1_treeP
mkdir -p /tmp/eng8pf1_tmp/$lane
cd $T
export PYTHONPATH=$T/tensor_cuda TMPDIR=/tmp/eng8pf1_tmp/$lane
if [ "$lane" = 99 ]; then export CUDA_VISIBLE_DEVICES=99; else export CUDA_VISIBLE_DEVICES=; fi
python3 -B -m pytest -q -p no:cacheprovider -rfE --rootdir=$T --basetemp=/tmp/eng8pf1_pt/F1d_HEADfile_$lane --junitxml=/tmp/eng8pf1_checks/F1d_HEADfile_$lane.xml -o junit_logging=all --continue-on-collection-errors $T/tensor_cuda/tests/test_eng8a_stand_in.py > /tmp/eng8pf1_checks/F1d_HEADfile_$lane.txt 2>&1
echo rc=$? >> /tmp/eng8pf1_checks/F1d_HEADfile_$lane.txt
