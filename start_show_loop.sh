#!/bin/bash
# Starts the show loop (main2.bash) in the tmux session "newscaster". Cron runs this
# at boot (@reboot); after the Dec 29-31 2026 outage the loop had to be restarted by
# hand after a power cycle.
#
# It waits for the clock to sync first: the Pi has no battery clock, so right after a
# boot it reads the time it shut down, and newscaster/schedule.py could start the
# wrong show. Without internet the clock never syncs, but no show could run anyway;
# the loop starts as soon as the network is back.
cd "$(dirname "$0")" || exit 1
mkdir -p logs

waited=0
until [ "$(timedatectl show -p NTPSynchronized --value)" = "yes" ]; do
    sleep 10
    waited=$((waited + 10))
done

if tmux has-session -t newscaster 2>/dev/null; then
    echo "[$(date --iso-8601=seconds)] show loop already running; nothing to do"
    exit 0
fi
tmux new-session -d -s newscaster "cd $(pwd) && bash main2.bash 2>&1 | tee -a logs/main2_loop.log"
echo "[$(date --iso-8601=seconds)] started the show loop after waiting ${waited}s for the clock"
