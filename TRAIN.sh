#!/usr/bin/env bash
# ==============================================================================
# TRAIN.sh - Kịch bản điều phối huấn luyện và kiểm tra trạng thái cho WSSS-PCRE
# Quản lý các tiến trình trên PASCAL VOC 2012:
#   - Baseline PCRE (train.sh)
#   - PP3: VOC SAM-PCRE (train_voc_sam_pcre.sh)
# ==============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

if [ -z "${PYTHON:-}" ]; then
    if [ -x "/home/jupyter-iec2024iot06/anaconda3/envs/wsss/bin/python3" ]; then
        PYTHON="/home/jupyter-iec2024iot06/anaconda3/envs/wsss/bin/python3"
    elif command -v conda &>/dev/null && conda info --envs | grep -q "/envs/wsss"; then
        PYTHON="$(conda info --base)/envs/wsss/bin/python3"
    else
        PYTHON="python3"
    fi
fi
export PYTHON
LOG_FILE="$ROOT_DIR/experiments/train_pipeline.log"
mkdir -p "$ROOT_DIR/experiments"

log() {
    local now
    now="$(date '+%Y-%m-%d %H:%M:%S')"
    echo "[$now] $*" | tee -a "$LOG_FILE"
}

show_help() {
    echo "Cách sử dụng: ./TRAIN.sh [TÙY CHỌN]"
    echo ""
    echo "Tùy chọn:"
    echo "  --all            (Mặc định) Chạy huấn luyện VOC SAM-PCRE nếu chưa có checkpoint."
    echo "  --sam-pcre       Chỉ chạy VOC SAM-PCRE (experiments/voc_sam_pcre)"
    echo "  --status         Kiểm tra trạng thái của các phương pháp (Đã xong / Chưa xong)"
    echo "  --wait           Tự động chờ GPU có đủ VRAM trống (>= 14 GB) thay vì thoát nếu bận"
    echo "  --help           Hiển thị trợ giúp này"
    exit 0
}

check_gpu() {
    log "Kiểm tra trạng thái phần cứng GPU..."
    local cuda_ok
    cuda_ok=$($PYTHON -c "import torch; print(torch.cuda.is_available() and torch.cuda.device_count() > 0)" 2>/dev/null || echo "False")

    if [ "$cuda_ok" != "True" ]; then
        log "⚠️ CẢNH BÁO: PyTorch không nhận diện được GPU CUDA (cuda.is_available = False)."
        return 1
    fi
    local gpu_info
    gpu_info=$("$PYTHON" -c 'import torch; print(f"{torch.cuda.get_device_name(0)} (Tong {torch.cuda.device_count()} GPU)")') || return 1
    log "✓ GPU CUDA đã sẵn sàng: $gpu_info"
    return 0
}

get_free_vram_mb() {
    local vram
    vram=$(nvidia-smi --query-gpu=memory.free --format=csv,nounits,noheader 2>/dev/null | head -n 1 || echo "0")
    echo "$vram" | tr -d '[:space:]'
}

wait_for_vram() {
    local min_vram=14000
    log "Đang kiểm tra dung lượng VRAM trống (yêu cầu tối thiểu ${min_vram} MiB)..."
    while true; do
        local free_vram
        free_vram=$(get_free_vram_mb)
        if [[ "$free_vram" =~ ^[0-9]+$ ]] && [ "$free_vram" -ge "$min_vram" ]; then
            log "✓ VRAM trống $free_vram MiB >= $min_vram MiB. Tiếp tục thực thi."
            break
        fi
        log "Đang chờ GPU... Hiện có: ${free_vram} MiB trống (cần: ${min_vram} MiB). Kiểm tra lại sau 30 giây..."
        sleep 30
    done
}

run_stage() {
    local name="$1"
    local script="$2"
    local target_ckpt="$3"
    local work_dir="$4"

    log "------------------------------------------------------------------------"
    log "▶ KIỂM TRA: $name"
    log "------------------------------------------------------------------------"

    if [ -f "$target_ckpt" ]; then
        log "✓ [BỎ QUA] $name đã có kết quả hoàn chỉnh tại:"
        log "   $target_ckpt"
        return 0
    fi

    log "Khởi chạy $name bằng lệnh: bash $script"
    if [ "${AUTO_WAIT:-0}" -eq 1 ]; then
        wait_for_vram
    fi

    local start_time
    start_time=$(date +%s)

    mkdir -p "$work_dir"
    set +e
    bash "$ROOT_DIR/$script" 2>&1 | tee -a "$work_dir/live_run.log" | tee -a "$LOG_FILE"
    local exit_code=${PIPESTATUS[0]}
    set -e

    local end_time
    end_time=$(date +%s)
    local duration=$(( (end_time - start_time) / 60 ))

    if [ $exit_code -eq 0 ]; then
        log "✓ [THÀNH CÔNG] $name hoàn tất sau $duration phút (Mã thoát: 0)."
    else
        log "❌ [LỖI] $name kết thúc với mã lỗi $exit_code sau $duration phút."
        return $exit_code
    fi
}

show_status() {
    echo "========================================================================"
    echo "📊 TRẠNG THÁI CÁC TIẾN TRÌNH THỰC NGHIỆM (PASCAL VOC 2012)"
    echo "========================================================================"

    local base_masks="experiments/inference_voc_val_20261119/full_baseline_rerun/baseline/metrics.json"
    if [ -f "$base_masks" ]; then
        echo "  [✓ HOÀN THÀNH] Baseline PCRE (CRF 74.22%): $base_masks"
    else
        echo "  [⌛ CHƯA CHẠY] Baseline PCRE: Cần chạy train.sh"
    fi

    local pp1_status="experiments/sam_cam_refinement_20261120/status.json"
    if [ -f "$pp1_status" ]; then
        echo "  [✓ HOÀN THÀNH] PP1 (SCSR 75.66%): $pp1_status"
    else
        echo "  [⌛ CHƯA CHẠY] PP1 (SCSR)"
    fi

    local pp2_metrics="experiments/sam_advanced_prompting_20261121/evaluation_uniform/metrics.json"
    if [ -f "$pp2_metrics" ]; then
        echo "  [✓ HOÀN THÀNH] PP2 (Unified NP+MMD 75.31%): $pp2_metrics"
    else
        echo "  [⌛ CHƯA CHẠY] PP2 (Unified NP+MMD): Cần chạy rerun_method2_delta_search.sh"
    fi

    local sam_pcre_ckpt="experiments/voc_sam_pcre/checkpoints/model_iter_20000.pth"
    if [ -f "$sam_pcre_ckpt" ]; then
        echo "  [✓ HOÀN THÀNH] PP3 (VOC SAM-PCRE 75.11% Raw / 75.67% CRF): $sam_pcre_ckpt"
    else
        echo "  [⌛ CHƯA CHẠY] PP3 (VOC SAM-PCRE): Cần chạy train_voc_sam_pcre.sh"
    fi
    echo "========================================================================"
    exit 0
}

MODE="all"
AUTO_WAIT=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h)
            show_help
            ;;
        --status)
            show_status
            ;;
        --wait)
            AUTO_WAIT=1
            shift
            ;;
        --sam-pcre|--all)
            MODE="sam_pcre"
            shift
            ;;
        *)
            echo "Tham số không hợp lệ: $1. Dùng --help để xem hướng dẫn."
            exit 1
            ;;
    esac
done

if ! check_gpu; then
    if [ "$AUTO_WAIT" -eq 1 ]; then
        log "Chế độ --wait được kích hoạt. Sẽ tiếp tục thăm dò GPU..."
        wait_for_vram
    else
        log "Dừng thực thi vì GPU chưa sẵn sàng. (Dùng thêm tham số --wait để tự động chờ GPU)."
        exit 1
    fi
fi

log "========================================================================"
log "🚀 BẮT ĐẦU ĐIỀU PHỐI HUẤN LUYỆN (Chế độ: $MODE)"
log "========================================================================"

run_stage "VOC SAM-PCRE" "train_voc_sam_pcre.sh"     "experiments/voc_sam_pcre/checkpoints/model_iter_20000.pth" "experiments/voc_sam_pcre"

log "========================================================================"
log "🎉 TẤT CẢ TIẾN TRÌNH YÊU CẦU ĐÃ HOÀN TẤT THÀNH CÔNG!"
log "========================================================================"
