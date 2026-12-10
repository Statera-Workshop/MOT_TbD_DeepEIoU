#!/usr/bin/env bash
# 추적기 최소 검증 (v1.2): 대표 검출기 3개 x 추적기, 인과성 검사 포함.
#   bash jobs/run_min.sh <tracker> [<tracker> ...]
#   MODE=full bash jobs/run_min.sh <tracker>     전체 검증: 검출 26개 전부 (v1.0 프로토콜)
# 결과: ~/mot_logs/track/kittimots_<det>/<tracker>.json. 전체 출력은 작업 로그에 그대로 남음.
# 종료 코드 1: 결과가 기대 개수보다 적거나(오류) 인과성 검사 FAIL.
set -u
D=~/mot_logs/dets/kittimots
if [ "${MODE:-min}" = full ]; then DETS=$(ls $D/*_reid.npz $D/fairmot.npz); else
  DETS="$D/cascade_rcnn_reid.npz $D/v6_reid.npz $D/centernet_reid.npz"; fi
log=$(mktemp)
for f in $DETS; do
  python tools/mot/run_tracker.py --source kittimots --dets "$f" --trackers "$@" --causal 2>&1 | grep -v "^Error importing"
done | tee "$log"
want=$(( $(echo $DETS | wc -w) * $# )); n=$(grep -c " HOTA " "$log"); bad=$(grep -c "causal FAIL" "$log")
echo "run_min ${MODE:-min}: $* -> $n/$want results, causal FAIL $bad"
rm -f "$log"
[ "$bad" -eq 0 ] && [ "$n" -eq "$want" ]
