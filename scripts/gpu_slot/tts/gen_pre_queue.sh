#!/bin/bash
# Writes queue wrappers of the preliminary five-arm stage into the shared GPU queue directory (lane 6).
#   gen_pre_queue.sh <queue dir> <binary dir> p0                       the plumbing check
#   gen_pre_queue.sh <queue dir> <binary dir> <block: P1..P4> [T]      one block of five slots (T for P2, P4)
# Blocks, seeds and arm order: docs/test-time-scaling-protocol.md, addendum 1, A4. Nothing is started here.
set -u
QD=${1:?queue dir}; BIN=${2:?binary dir}; B=${3:?p0 or P1..P4}; T=${4:-0}
W=$(cd "$(dirname "$0")/../../.." && pwd)
wrap() {   # <file name> <environment> <arguments of run_pre.sh>
    printf '#!/bin/bash\n# tts-eval, PRELIMINARY five-arm stage on development tasks (not an official score): %s\ncd %s || exit 1\n%s BIN=%s exec scripts/gpu_slot/tts/run_pre.sh %s\n' "$3" "$W" "$2" "$BIN" "$3" > "$QD/$1"
    chmod +x "$QD/$1"; echo "queued $1"
}
case $B in
    p0) wrap 600_tts_pre_p0_plumbing.sh "PRE_TASKS=interleaved-vigenere,glycan-ms2-elucidation PRE_WALL_S=900" "p0 5 wall 7" ;;
    P1) i=0; for a in 1 2 3 4 5; do i=$((i + 1)); wrap 61${i}_tts_pre_P1_W_s1101_arm$a.sh "" "P1_W_s1101_arm$a $a wall 1101"; done ;;
    P1r2) wrap 612r_tts_pre_P1_W_s1101_arm2r.sh "" "P1_W_s1101_arm2r 2 wall 1101" ;;        # repeat of the arm 2 slot (addendum 1b)
    P2) [ "$T" -gt 0 ] || { echo "P2 needs T"; exit 2; }; i=0; for a in 2 3 4 5 1; do i=$((i + 1)); wrap 62${i}_tts_pre_P2_T_s1101_arm$a.sh "" "P2_T_s1101_arm$a $a token 1101 $T"; done ;;
    P3) i=0; for a in 3 4 5 1 2; do i=$((i + 1)); wrap 63${i}_tts_pre_P3_W_s2202_arm$a.sh "" "P3_W_s2202_arm$a $a wall 2202"; done ;;
    P4) [ "$T" -gt 0 ] || { echo "P4 needs T"; exit 2; }; i=0; for a in 4 5 1 2 3; do i=$((i + 1)); wrap 64${i}_tts_pre_P4_T_s2202_arm$a.sh "" "P4_T_s2202_arm$a $a token 2202 $T"; done ;;
    # addendum 2 (owner's refinement): arm 1 against the hierarchical arms 4b and 5b; arms 2-5 keep their P1 runs
    Q1) wrap 631_tts_pre_Q1_W_s1101_arm5b.sh "" "Q1_W_s1101_arm5b 5b wall 1101"; wrap 632_tts_pre_Q1_W_s1101_arm4b.sh "" "Q1_W_s1101_arm4b 4b wall 1101" ;;
    Q2) [ "$T" -gt 0 ] || { echo "Q2 needs T"; exit 2; }; i=0; for a in 4b 5b 1; do i=$((i + 1)); wrap 64${i}_tts_pre_Q2_T_s1101_arm$a.sh "" "Q2_T_s1101_arm$a $a token 1101 $T"; done ;;
    Q3) i=0; for a in 5b 1 4b; do i=$((i + 1)); wrap 65${i}_tts_pre_Q3_W_s2202_arm$a.sh "" "Q3_W_s2202_arm$a $a wall 2202"; done ;;
    Q4) [ "$T" -gt 0 ] || { echo "Q4 needs T"; exit 2; }; i=0; for a in 1 4b 5b; do i=$((i + 1)); wrap 66${i}_tts_pre_Q4_T_s2202_arm$a.sh "" "Q4_T_s2202_arm$a $a token 2202 $T"; done ;;
    # addendum 3 (owner's redesign): calibration of the single agent on the pilot set, then arms A-D there
    C1) wrap 671_tts_cal_C1_W_s1101_arm1.sh "PRE_SET=pilot" "C1_W_s1101_arm1 1 wall 1101" ;;
    # addendum 3a: plumbing check of the adaptive fork (two pilot tasks outside the calibration set; triggers lowered so that a fork happens)
    X0) wrap 672_tts_af_X0_plumbing.sh "PRE_SET=pilot PRE_TASKS=large-scale-text-editing,qemu-startup PRE_WALL_S=700 PRE_TSTAR=20000 PRE_AF_EXTRA='{\"af_same_error\":1,\"af_fail_streak\":1,\"af_gap_turns\":1}'" "${X0_ID:-X0} D wall 7" ;;
    # blocks E: W* T* G* from the calibration (arguments 4-6); E1..E4 as registered
    E1) i=0; for a in C D 4b; do i=$((i + 1)); wrap 68${i}_tts_af_E1_W_s1101_arm$a.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "E1_W_s1101_arm$a $a wall 1101"; done ;;
    E2) i=0; for a in 1 C; do i=$((i + 1)); wrap 69${i}_tts_af_E2_W_s2202_arm$a.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "E2_W_s2202_arm$a $a wall 2202"; done ;;
    E3) wrap 693_tts_af_E3_T_s1101_armC.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "E3_T_s1101_armC C token 1101 $5" ;;
    E4) wrap 694_tts_af_E4_G_s1101_armC.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "E4_G_s1101_armC C gpu 1101 ${6:?G*}" ;;
    # addendum 3c: arm C2 (binary of 3c) and the second seed of arm A; F1..F4 in the order of priority
    F1) wrap 695_tts_af_F1_W_s2202_arm1.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "F1_W_s2202_arm1 1 wall 2202"; wrap 696_tts_af_F1_W_s2202_armC2.sh "PRE_SET=pilot PRE_WALL_S=$4 PRE_TSTAR=$5" "F1_W_s2202_armC2 C2 wall 2202" ;;
    F2) wrap 697_tts_af_F2_W_s1101_armC2.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "F2_W_s1101_armC2 C2 wall 1101" ;;
    F3) wrap 698_tts_af_F3_T_s1101_armC2.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "F3_T_s1101_armC2 C2 token 1101 $5" ;;
    F4) wrap 699_tts_af_F4_G_s1101_armC2.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "F4_G_s1101_armC2 C2 gpu 1101 ${6:?G*}" ;;
    *) echo "unknown block $B"; exit 2 ;;
esac
