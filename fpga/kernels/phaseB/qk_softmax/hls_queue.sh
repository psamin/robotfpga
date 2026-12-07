#!/bin/sh
# Runs the csynth set one after another, each only when no other vitis_hls.exe runs on the machine, and retries
# when another run starts first: QKS_TOPS (default "tail base fused") at QKS_PERIOD (default 4.67 ns); then fused
# at 4.0 ns if QKS_ALSO_40=1.
HERE="$(cd "$(dirname "$0")" && pwd)"
P=${QKS_PERIOD:-4.67}
one() {  # top period log
  while true; do
    while tasklist 2>/dev/null | grep -qi vitis_hls.exe; do sleep 2; done
    echo "$(date) start $1 $2"
    out=$(QKS_TOP=$1 QKS_PERIOD=$2 sh "$HERE/hls_run.sh" "$3")
    echo "$out"
    case "$out" in
      *"not started"*) continue ;;
    esac
    echo "$(date) end $1 $2"
    return
  done
}
for top in ${QKS_TOPS:-tail base fused}; do
  one "$top" "$P" "qks_${top}_p$(echo "$P" | tr -d .)"
done
if [ "$QKS_ALSO_40" = "1" ]; then
  one fused 4.0 qks_fused_p40
fi
