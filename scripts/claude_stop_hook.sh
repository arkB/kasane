#!/bin/bash
# Claude Code の Stop hook。保存を切り離したプロセスに任せてすぐ戻る。
# 保存は 1 件ずつ順に実行し、出力と失敗は data/hook.log に残す。
# 使い方: stdin に hook の JSON を渡して bash scripts/claude_stop_hook.sh
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd) || exit 1
LOG=${KASANE_HOOK_LOG:-$ROOT/data/hook.log}

if [ "${1:-}" = "--worker" ]; then
    transcript=$2
    # メモリが足りないときは他の常駐サービスより先に終了させる
    echo 500 2>/dev/null >/proc/self/oom_score_adj
    export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
    cd "$ROOT" || exit 1
    # transcript は非同期に書かれるので、最後の応答が反映されるのを少し待つ
    sleep 2
    # 同時に走らせない。後から来た実行は待ってから最新の transcript を読む
    exec 9>"$LOG.lock"
    flock 9
    timeout 4h nice -n 10 "${UV:-$HOME/.local/bin/uv}" run kasane save --transcript "$transcript"
    status=$?
    if [ "$status" -ne 0 ]; then
        echo "$(date '+%F %T') - ERROR - save exited with status $status: $transcript"
    fi
    exit "$status"
fi

transcript=$(jq -r '.transcript_path // empty') || exit 1
[ -n "$transcript" ] || exit 0
mkdir -p "$(dirname "$LOG")" || exit 1
if [ -f "$LOG" ] && [ "$(stat -c %s "$LOG")" -gt 1048576 ]; then
    mv -f "$LOG" "$LOG.1"
fi
# setsid で切り離すので、セッション終了や hook の timeout の影響を受けない
setsid -f bash "$0" --worker "$transcript" >>"$LOG" 2>&1 </dev/null
