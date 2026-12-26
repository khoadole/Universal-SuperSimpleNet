"""MỘT bản cài đặt duy nhất cho điểm ảnh TRIỂN KHAI (deployed statistic).

Audit 2026-08-31/09-01 (cả hai audit độc lập) phát hiện: `audit/scripts/fp_operating_point.py`
chấm bằng S = sigmoid(score) thô, còn `tools/calibrate.py`/`tools/predict.py` triển khai
C = S × (top1% − median) trên map sigmoid 512² đã cắt biên 5%. Hai con số khác nhau
→ bảng recall/FPR đã công bố không xác nhận đúng luật đang giao cho khách.

Từ nay: MỌI script (calibrate, predict, operating-point, eval) phải lấy readout từ đây.
Công thức sao chép ĐÚNG TỪNG PHÉP TÍNH từ tools/calibrate.py::run() (bản gốc trước
2026-09-01); parity test: audit/scripts/test_score_parity.py.
"""
import torch


@torch.no_grad()
def deployed_readout(model, x, margin: float = 0.05):
    """Trả dict các thống kê ảnh cho một batch, y hệt calibrate.py/predict.py.

    C  = S × (T1 − MD)  ← con số DUY NHẤT dùng để đặt ngưỡng và quyết định OK/NG
    S  = sigmoid(điểm head ảnh)
    T1 = mean top-1% pixel của map sigmoid 512², đã bỏ biên `margin`
    MD = median pixel vùng trong; MX = max pixel vùng trong
    """
    amap, score = model(x)
    amap = torch.sigmoid(amap.float())
    s = torch.sigmoid(score.float())
    b, _, h, w = amap.shape
    m = int(margin * min(h, w))
    inner = amap[:, 0, m:h - m, m:w - m].reshape(b, -1) if m > 0 else amap.reshape(b, -1)
    k = max(1, int(round(0.01 * inner.shape[1])))
    t1 = inner.topk(k, dim=1).values.mean(dim=1)
    md = inner.median(dim=1).values
    mx = inner.max(dim=1).values
    return {
        "C": s * (t1 - md),
        "S": s,
        "T1": t1,
        "MD": md,
        "MX": mx,
    }
