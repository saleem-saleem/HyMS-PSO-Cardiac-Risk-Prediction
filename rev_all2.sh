#!/bin/bash
cd /home/claude/exp/code
export PYTHONPATH=/home/claude/exp/code OMP_NUM_THREADS=1
while pgrep -f "rev_extra.py prep" > /dev/null; do sleep 20; done
python3 rev_extra.py prep 2
python3 rev_extra.py mia 2
python3 rev_extra.py scal 2
python3 rev_extra.py filt 2 COLON,LEUK,PROS
echo ALLDONE2
